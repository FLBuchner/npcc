"""Vines of Rosenblatt pair copulas, and the structures they are fitted on.

A vine is fitted along a structure it is given. Two functions choose one from
copula-scale data, as the structure mixture of
:class:`~npcc.core.mixture.RosenblattMixture` does: :func:`select_structure`
runs Dissmann's algorithm, and :func:`weighted_random_structure` draws random
spanning trees that favor strongly dependent pairs. Both pool the data over
the covariates and fit nonparametric (TLL) pair copulas to score edges.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, Self, cast

import numpy as np
import pyvinecopulib as pv
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import (
  BicopLike,
  ConditioningContext,
  ControlsLike,
  NonSimplifiedContext,
  VinecopBase,
)
from pyvinecopulib.core.extend import prepare_covariates, to_numpy

from npcc.core._forecast import restricted_rows
from npcc.core._placement import TensorPlacement, resolve_device
from npcc.core._transform import TRANSFORMS, Transform
from npcc.core._trim import spread_gaps
from npcc.core.bicop import RosenblattBicop, _reject_discrete
from npcc.core.controls import bicop_controls

if TYPE_CHECKING:
  # Upstream's fitter aliases; its public `core` does not re-export them.
  from pyvinecopulib.core._vinecop_fit_engines import FitEdge, FitLevel


def _complete(u: torch.Tensor) -> torch.Tensor:
  """The rows of ``u`` without a missing value."""
  return u[~u.isnan().any(dim=1)]


def select_structure(u: torch.Tensor) -> RVineStructure:
  """The structure Dissmann's algorithm selects on ``u`` with TLL pairs.

  pyvinecopulib's compiled selection, with the transformation local-likelihood
  family as the only one and otherwise default controls, on one thread. It
  sees the copula-scale data only, pooled over any covariates, and only its
  complete rows: a row with a missing value is a gap of a chronological series.

  Parameters
  ----------
  u : torch.Tensor, shape (n, d)
      Copula-scale observations, NaN where missing.

  Returns
  -------
  pyvinecopulib.RVineStructure
      The selected structure.
  """
  controls = pv.FitControlsVinecop(
    family_set=[pv.BicopFamily.tll], num_threads=1
  )
  data = to_numpy(_complete(u), dtype=np.float64)
  # pyvinecopulib's compiled `Vinecop` is untyped here.
  selected = pv.Vinecop.from_data(data, controls=controls).structure
  return cast("RVineStructure", selected)


def weighted_random_structure(u: torch.Tensor, seed: int) -> RVineStructure:
  """A structure of weighted random spanning trees on ``u``.

  :func:`select_structure`'s call with pyvinecopulib's ``random_weighted``
  tree algorithm: each tree is a random spanning tree drawn with probability
  proportional to the product of its edges' absolute Kendall's taus, rather
  than the maximum one. TLL pairs and one thread, as there, and the data are
  pooled over any covariates and read at their complete rows.

  Parameters
  ----------
  u : torch.Tensor, shape (n, d)
      Copula-scale observations, NaN where missing.
  seed : int
      The draw's seed; the same ``u`` and seed give the same structure.

  Returns
  -------
  pyvinecopulib.RVineStructure
      The drawn structure.
  """
  controls = pv.FitControlsVinecop(
    family_set=[pv.BicopFamily.tll],
    tree_algorithm="random_weighted",
    seeds=[seed],
    num_threads=1,
  )
  data = to_numpy(_complete(u), dtype=np.float64)
  # pyvinecopulib's compiled `Vinecop` is untyped here.
  drawn = pv.Vinecop.from_data(data, controls=controls).structure
  return cast("RVineStructure", drawn)


class _Edge(NamedTuple):
  """One edge's variables: its pair arguments' and its conditioning set."""

  first: int
  second: int
  given: frozenset[int]


class _TrainingPair:
  """A pair just fitted, as the fit cascade sees it.

  The cascade reads the next tree's pseudo-observations off each fitted
  pair's ``hfunc1`` and ``hfunc2`` at the rows the pair was fitted on. This
  view answers both with the pair's out-of-fold values at those rows,
  :meth:`~npcc.core.bicop.RosenblattBicop.fitted_hfunc1` and
  :meth:`~npcc.core.bicop.RosenblattBicop.fitted_hfunc2`, so no pseudo-
  observation of a later tree was computed by a backend that had seen it.
  It answers nothing else, and :meth:`RosenblattVinecop.set_pair_copulas`
  installs the pair it wraps.
  """

  supports_covariates: bool = True

  def __init__(self, pair: RosenblattBicop, n: int) -> None:
    self.pair = pair
    self._n = n

  @classmethod
  def wrap(cls, pair: object, n: int) -> _TrainingPair:
    """Wrap a just-fitted pair, refusing one without out-of-fold readings."""
    if not isinstance(pair, RosenblattBicop):
      raise TypeError(
        f"RosenblattVinecop fits RosenblattBicop pairs; got "
        f"{type(pair).__name__}. Pass a fit_edge of your own to fit another."
      )
    return cls(pair, n)

  def _check_rows(self, u: torch.Tensor) -> None:
    if u.shape[0] != self._n:
      raise RuntimeError(
        f"A pair in the fit cascade must be evaluated at its {self._n} "
        f"fitted rows; got {u.shape[0]}."
      )

  def hfunc1(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    del x
    self._check_rows(u)
    return self.pair.fitted_hfunc1()

  def hfunc2(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    del x
    self._check_rows(u)
    return self.pair.fitted_hfunc2()


class _ScoredContext(ConditioningContext[torch.Tensor]):
  """A conditioning context whose ``u_D`` reaches the pairs as ``g(u_D)``.

  ``u_D`` are copula-scale scores, as is the conditioning score a pair
  transforms itself, so a vine whose pairs map that score through a feature
  transform ``g`` maps these too, through the same ``g`` after the same clamp
  at ``eps``: every copula-scale feature an edge's backend meets is then on
  one scale, and on the one a chain factor hands its backend. The wrapped
  context still decides what an edge conditions on; this changes only the
  scale its ``u_D`` arrives on, and the external covariates never pass
  through ``g``.
  """

  def __init__(
    self,
    inner: ConditioningContext[torch.Tensor],
    feature_transform: Transform,
    eps: float,
  ) -> None:
    self.inner = inner
    self.feature_transform = feature_transform
    self.eps = eps
    self.assembles_conditioning = inner.assembles_conditioning

  def edge_context(
    self, *, u_D: torch.Tensor | None = None, x: torch.Tensor | None = None
  ) -> torch.Tensor | None:
    """The wrapped context's ``x_e``, built on ``g(u_D)``.

    Parameters
    ----------
    u_D : torch.Tensor, shape (n, len(D)), or None, optional
        The edge's conditioning-set values.
    x : torch.Tensor, shape (n, p), or None, optional
        External covariates, passed on untransformed.

    Returns
    -------
    torch.Tensor, or None
        What the wrapped context assembles from ``g(u_D)`` and ``x``.
    """
    if u_D is not None:
      clamped = torch.clamp(u_D, self.eps, 1.0 - self.eps)
      u_D = TRANSFORMS[self.feature_transform].forward(clamped)
    return self.inner.edge_context(u_D=u_D, x=x)


def _out_of_fold_level(fit_level: FitLevel) -> FitLevel:
  """A whole-tree fitter whose pairs the cascade reads out of fold."""

  def level(
    tree: int, u_level: torch.Tensor, types: list[tuple[str, str]]
  ) -> Sequence[BicopLike[torch.Tensor]]:
    n = int(u_level.shape[1])
    return [
      cast("BicopLike[torch.Tensor]", _TrainingPair.wrap(pair, n))
      for pair in fit_level(tree, u_level, types)
    ]

  return level


class RosenblattVinecop(TensorPlacement, VinecopBase[torch.Tensor]):
  """Fixed-structure vine of Rosenblatt pair copulas.

  Each edge contains a fitted :class:`RosenblattBicop`. Under the default
  non-simplified context, higher-tree edges receive their vine conditioning-set
  values followed by any external covariates; under a simplified one they
  receive the external covariates only. The conditioning-set values are
  copula-scale scores, and they reach the pairs through the pairs'
  ``feature_transform``, as each pair's own conditioning score does; the
  external covariates never do.

  Parameters
  ----------
  pair_copulas
    Fitted pair copulas arranged as ``[tree][edge]``. ``None`` creates an unfitted
    vine whose pairs can subsequently be estimated with :meth:`fit`.
  structure
    R-vine structure defining the edge layout and order.
  var_types
    Variable types in variable order. Only continuous variables are currently
    supported by :class:`RosenblattBicop`.
  device
    Device this vine evaluates on: every input is placed onto it, and it is
    where sampling draws. For a fitted vine, omitting it adopts the pair
    copulas' common device and supplying a different one is refused. For an
    unfitted vine there are no pairs to read, so it resolves the same way the
    fit controls do -- CUDA when available, CPU otherwise.
  context
    What each edge conditions on. ``None`` means
    :class:`~pyvinecopulib.core.NonSimplifiedContext`, ``[u_D, x]``;
    :class:`~pyvinecopulib.core.SimplifiedContext` forwards ``x`` alone.

  Notes
  -----
  **Density and draws.** Every pair has two regressions, one per direction. A
  product that takes one direction per edge is a density when the directions
  follow an order the variables can be drawn in, and an untruncated vine has
  ``2 ** (d - 1)`` such orders (:meth:`removal_orders`). :meth:`logpdf`,
  :meth:`pdf` and :meth:`loglik` are those of the equal-weight mixture over
  all of them, computed by the recursion of :meth:`mix_orders`, and
  :meth:`sample` and :meth:`cdf` draw from that mixture, so the density and
  the draws describe one distribution. At ``d = 2`` it is the pair's own
  average of its two directions. :meth:`fitted_logpdf` is the same density at
  the fitted rows.

  **One order.** :meth:`rosenblatt`, :meth:`inverse_rosenblatt` and
  :meth:`sample_conditional` work along the structure's own order alone, and
  so does :meth:`sample_along_order`. They are the transforms and the draws of
  that order's density, ``u_given_v.sum(dim=0)`` of
  :meth:`logpdf_by_direction`, not of the mixture: the Rosenblatt transform of
  the mixture's draws is not uniform.

  **Pair by pair.** :meth:`pair_average_logpdf` multiplies the pairs' own
  averaged densities. For ``d >= 3`` that is in general not a density.

  Public numerical methods accept and return torch tensors. Quasi-random
  sampling uses pyvinecopulib's NumPy-based sampling utility internally and
  converts its result to torch at that boundary.
  """

  supports_covariates: bool = True
  # `VinecopBase` defaults this to `True`, and weights now ride in the controls
  # rather than in a `fit` argument -- so leaving the default would have this
  # vine accept a weighted-looking call and return the unweighted fit. Its
  # pairs are `RosenblattBicop`, whose inner backends take no weights.
  supports_weights: bool = False
  bicop_class: ClassVar[type[RosenblattBicop]] = RosenblattBicop

  def __init__(
    self,
    pair_copulas: list[list[RosenblattBicop]] | None,
    structure: RVineStructure,
    *,
    var_types: list[str] | None = None,
    device: str | torch.device | None = None,
    context: ConditioningContext[torch.Tensor] | None = None,
  ) -> None:
    # At construction rather than per edge: every pair in this vine is a
    # `RosenblattBicop`, which models no atoms, so the vine can say so once
    # instead of letting each edge discover it partway through a fit.
    _reject_discrete(var_types)

    self.pair_copulas: list[list[RosenblattBicop]] = []

    self._bind_vine(
      structure,
      NonSimplifiedContext() if context is None else context,
      var_types=var_types,
    )

    if pair_copulas is None:
      self._set_placement(device)
      return

    self._install_pairs(pair_copulas, device=device)

  def _install_pairs(
    self,
    pair_copulas: Sequence[Sequence[BicopLike[torch.Tensor] | _TrainingPair]],
    *,
    device: str | torch.device | None = None,
  ) -> None:
    """Check a pair-copula matrix and adopt it, with the device it lives on.

    The pairs themselves are shared, not copied: a caller handing in fitted
    pair copulas keeps them, and the fit engine's output has no other owner.
    Only the lists are this vine's own, so a later mutation of the caller's
    sequence cannot reshape the vine.

    For each pair, the implementation is checked; for the matrix, one tree per
    truncation level and ``d - tree - 1`` edges in each. The pairs must share
    one device, which is this vine's; a requested ``device`` must be it. A pair
    the fit cascade saw through a :class:`_TrainingPair` is installed as the
    pair it wraps.
    """
    pair_copulas = [
      [p.pair if isinstance(p, _TrainingPair) else p for p in row]
      for row in pair_copulas
    ]
    for pair in (pair for row in pair_copulas for pair in row):
      if not isinstance(pair, RosenblattBicop):
        raise TypeError(
          f"RosenblattVinecop hosts RosenblattBicop pairs; got "
          f"{type(pair).__name__}."
        )
    checked = cast(
      "list[list[RosenblattBicop]]", [list(row) for row in pair_copulas]
    )

    if len(checked) != self.trunc_lvl:
      raise ValueError(
        f"pair_copulas has {len(checked)} trees, expected {self.trunc_lvl}."
      )
    for tree, row in enumerate(checked):
      expected_edges = self.d - tree - 1
      if len(row) != expected_edges:
        raise ValueError(
          f"pair_copulas tree {tree} has {len(row)} edges, "
          f"expected {expected_edges}."
        )

    pair_devices = {pair._device for row in checked for pair in row}
    if len(pair_devices) > 1:
      devices = ", ".join(sorted(str(d) for d in pair_devices))
      raise ValueError(
        f"All pair copulas must use the same device; found: {devices}."
      )

    requested = None if device is None else resolve_device(device)
    if pair_devices:
      pair_device = next(iter(pair_devices))
      if requested is not None and requested != pair_device:
        raise ValueError(
          f"Requested vine device {requested} does not match "
          f"pair-copula device {pair_device}."
        )
      requested = pair_device

    scales = {
      (pair.feature_transform, pair.eps) for row in checked for pair in row
    }
    if len(scales) > 1:
      raise ValueError(
        f"All pair copulas must share one feature_transform and eps; found "
        f"{sorted(scales)}. Fit every pair under the same controls."
      )

    self.pair_copulas = checked
    self._set_placement(requested)
    if scales:
      self._score_context(*scales.pop())

  def _score_context(self, feature_transform: Transform, eps: float) -> None:
    """Hand every edge its ``u_D`` on its pairs' feature scale.

    Wraps the context in a :class:`_ScoredContext` under a feature transform
    other than the identity, and leaves it as it was under the identity, so
    an identity vine assembles exactly what its context does. Idempotent: a
    context wrapped before is unwrapped first, as a refit or a reinstall
    reaches here again.
    """
    context = self._context
    if isinstance(context, _ScoredContext):
      context = context.inner
    if feature_transform != "identity":
      context = _ScoredContext(context, feature_transform, eps)
    self._context = context

  def fit(
    self,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    var_types: list[str] | None = None,
    x: torch.Tensor | None = None,
    fit_edge: FitEdge | None = None,
    fit_level: FitLevel | None = None,
  ) -> Self:
    """Fit every pair along the fixed structure, on this vine's placement.

    **Placement.** The inherited implementation hands the inputs to the fit
    engine untouched -- which is right for a vine whose pairs answer in
    whatever namespace they were given, and wrong here: the engine allocates
    its per-tree scratch in the namespace of the ``u`` it received, while a
    :class:`~npcc.core.bicop.RosenblattBicop` always answers in torch on its
    own device. Handed a NumPy ``u``, the cascade would try to assign a CUDA
    tensor into a NumPy row.

    **Pseudo-observations.** Each tree after the first is fitted on the
    h-functions of the tree before it at the training rows. Unless a
    ``fit_edge`` is given, those are read out of fold: each value comes from
    a backend that did not have that row's response in its context (see
    :meth:`~npcc.core.bicop.RosenblattBicop.fitted_hfunc1`), with as many
    folds as the controls' ``pit_folds``. A ``fit_level``'s pairs are read
    the same way. A ``fit_edge`` of the caller's own has its pairs'
    ``hfunc1`` and ``hfunc2`` read at the training rows instead.

    For a chronological backend those out-of-fold values are prequential:
    each tree's conditional PIT at row ``s`` is forecast from the rows before
    ``s`` alone, so every tree's inputs are one-step-ahead.

    **Feature scale.** Every copula-scale score an edge conditions on -- its
    own conditioning score and its conditioning-set values ``u_D`` -- reaches
    its backend through the controls' ``feature_transform``, after the clamp
    at their ``eps``, so the backends of a vine and of a
    :class:`~npcc.core.chaincop.RosenblattChaincop` fitted under the same
    controls see their scores on one scale. The vine keeps that transform
    for its evaluations, which read it off the pairs it holds.

    **Gap rows.** A row of ``u`` with a missing value is a gap in every edge,
    and so is a row whose conditional PIT a lower tree could not forecast:
    its warm-up rows. A time-series backend keeps them in its history; a
    tabular one refuses them.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Pseudo-observations, in any form ``torch.as_tensor`` accepts.
    controls : ControlsLike, or None, optional
        Backend and numerical configuration, passed to every pair.
    var_types : list of str, or None, optional
        One ``"c"`` per variable; only continuous pairs are supported.
    x : array, shape (n, p), or None, optional
        External covariates, threaded to every pair alongside each edge's
        conditioning values.
    fit_edge : callable, or None, optional
        Per-edge pair fitter; defaults to fitting ``bicop_class`` and reading
        it out of fold.
    fit_level : callable, or None, optional
        Whole-tree fitter, which upstream prefers for a level whose edges
        condition on nothing; each pair it returns must be a
        :class:`~npcc.core.bicop.RosenblattBicop`, read out of fold.

    Returns
    -------
    RosenblattVinecop
        ``self``, so the call chains.
    """
    narrowed = bicop_controls(controls)
    self._score_context(narrowed.feature_transform, narrowed.eps)
    return super().fit(
      spread_gaps(self._prep(u)),
      controls,
      var_types=var_types,
      x=None if x is None else self._prep(x),
      fit_edge=fit_edge,
      fit_level=None if fit_level is None else _out_of_fold_level(fit_level),
    )

  @classmethod
  def _resolve_fit_edge(
    cls, fit_edge: FitEdge | None, controls: ControlsLike | None
  ) -> FitEdge:
    """The pair fitter, handing the cascade out-of-fold h-functions.

    An explicit ``fit_edge`` wins, as upstream's. The default fits
    ``bicop_class`` as upstream's does; what changes is only what the
    cascade reads off the pair, through :class:`_TrainingPair`. Every entry
    point that fits pairs -- :meth:`fit`, :meth:`from_data` -- resolves its
    fitter here.
    """
    if fit_edge is not None:
      return fit_edge
    fit_pair = super()._resolve_fit_edge(None, controls)

    def out_of_fold(
      tree: int,
      edge: int,
      u_e: torch.Tensor,
      x_e: torch.Tensor | None = None,
    ) -> BicopLike[torch.Tensor]:
      pair = fit_pair(tree, edge, u_e, x_e)
      # Not a full pair: the cascade reads only its h-functions, and
      # `_install_pairs` installs the pair it wraps.
      return cast(
        "BicopLike[torch.Tensor]", _TrainingPair.wrap(pair, int(u_e.shape[0]))
      )

    return out_of_fold

  @classmethod
  def from_data(
    cls,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    structure: RVineStructure | None = None,
    var_types: list[str] | None = None,
    x: torch.Tensor | None = None,
    fit_edge: FitEdge | None = None,
    fit_level: FitLevel | None = None,
  ) -> Self:
    """Construct a vine on a given structure and :meth:`fit` it.

    Upstream's factory fits a simplified vine and then constructs a
    non-simplified one around its pairs; this constructs first, with the
    default non-simplified context, and fits along it, so the pairs condition
    on what the vine evaluates them with.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Pseudo-observations.
    controls : ControlsLike, or None, optional
        Backend and numerical configuration; its ``device``, when it names
        one, is the vine's.
    structure : RVineStructure
        The structure. Required: selection would fit a Rosenblatt pair,
        two backend regressions, on every candidate edge; choose one with
        :func:`select_structure`, which scores the edges with TLL pairs.
    var_types : list of str, or None, optional
        One ``"c"`` per variable.
    x : array, shape (n, p), or None, optional
        External covariates.
    fit_edge, fit_level : callable, or None, optional
        As in :meth:`fit`.

    Returns
    -------
    RosenblattVinecop
        The fitted vine.

    Raises
    ------
    NotImplementedError
        If ``structure`` is not given.
    """
    if structure is None:
      raise NotImplementedError(
        f"{cls.__name__}.from_data must be given a structure: selection "
        "would fit a Rosenblatt pair on every candidate edge. Pass "
        "structure=select_structure(u)."
      )
    vine = cls(
      None,
      structure,
      var_types=var_types,
      device=None if controls is None else controls.to_dict().get("device"),
    )
    return vine.fit(
      u,
      controls,
      var_types=var_types,
      x=x,
      fit_edge=fit_edge,
      fit_level=fit_level,
    )

  def select(
    self,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    var_types: list[str] | None = None,
    x: torch.Tensor | None = None,
    fit_edge: FitEdge | None = None,
    fit_level: FitLevel | None = None,
  ) -> Self:
    """Refuse: this vine is fitted along a structure chosen elsewhere.

    Upstream's selection fits a pair on every candidate edge of every tree
    and keeps the best, so here it would fit a Rosenblatt pair, two backend
    regressions, on each; that is not supported and not tested. Its pairs
    can be flipped, so the base would otherwise run it.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Pseudo-observations.
    controls : ControlsLike, or None, optional
        Fit configuration.
    var_types : list of str, or None, optional
        One ``"c"`` per variable.
    x : torch.Tensor, shape (n, p), or None, optional
        External covariates.
    fit_edge, fit_level : callable, or None, optional
        As in :meth:`fit`.

    Returns
    -------
    RosenblattVinecop
        Never; this raises.

    Raises
    ------
    NotImplementedError
        Always. Choose the structure on the pseudo-observations with
        :func:`select_structure`, or a parametric pyvinecopulib vine, and
        pass it to :meth:`fit` or :meth:`from_data`.
    """
    del u, controls, var_types, x, fit_edge, fit_level
    raise NotImplementedError(
      f"{type(self).__name__}.select must not be called: selection would "
      "fit a Rosenblatt pair on every candidate edge, which is unsupported "
      "and untested. Select the structure elsewhere, on the "
      "pseudo-observations, with select_structure(u) or a parametric "
      "pyvinecopulib vine, then pass it to from_data(u, controls, "
      "structure=...) or to RosenblattVinecop(None, structure).fit(u, "
      "controls)."
    )

  def _check_order_mixture(self, name: str, instead: str) -> None:
    """Refuse a vine whose mixture over the drawing orders is not defined.

    A truncated vine leaves its last trees open, so its orders are not the
    ``2 ** (d - 1)`` of one completed vine. A Sinkhorn projection rescales a
    pair's averaged density, and the mixture reads the two directions before
    any average, so it would drop the projection.
    """
    if self.trunc_lvl != self.d - 1:
      raise ValueError(
        f"{name} must be read on an untruncated vine, whose drawing orders it "
        f"averages over; got trunc_lvl {self.trunc_lvl} on {self.d} "
        f"variables. Use {instead}."
      )
    self._check_fitted()
    projected = {
      pair.sinkhorn_iters
      for row in self.pair_copulas
      for pair in row
      if pair.sinkhorn_iters is not None
    }
    if projected:
      raise ValueError(
        f"{name} must be read with sinkhorn_iters=None; got "
        f"{sorted(projected)}. The mixture over the drawing orders reads each "
        f"pair's two directions, which the projection does not rescale. Use "
        f"{instead}."
      )

  def _check_fitted(self) -> None:
    if not any(self.pair_copulas):
      raise RuntimeError(
        "RosenblattVinecop must be fitted before it is evaluated; call fit."
      )

  def fitted_logpdf(self) -> torch.Tensor:
    """The copula log-density at each fitted row, out of fold.

    :meth:`logpdf`'s mixture over the drawing orders, at the rows the vine was
    fitted on: :meth:`mix_orders` of the directions
    :meth:`fitted_logpdf_by_direction` gives, each read at that row's own
    pseudo-observations off backends that did not have them in their context.
    For a chronological backend this is the one-step-ahead log density of the
    copula, each edge's forecast issued from the rows before.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` at a gap or warm-up row of any
        edge.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    ValueError
        If the vine is truncated, or a pair projects its density.
    """
    self._check_order_mixture(
      "RosenblattVinecop.fitted_logpdf", "fitted_pair_average_logpdf"
    )
    return self.mix_orders(*self._fitted_directions())

  def fitted_pair_average_logpdf(self) -> torch.Tensor:
    """The product of the pairs' averages at each fitted row, out of fold.

    :meth:`pair_average_logpdf` at the rows the vine was fitted on: the sum
    over the edges of each pair's
    :meth:`~npcc.core.bicop.RosenblattBicop.fitted_logpdf`. For ``d >= 3`` it
    is in general not the logarithm of a density; :meth:`fitted_logpdf` is.

    Returns
    -------
    torch.Tensor, shape (n,)
        One value per fitted row; ``nan`` at a gap or warm-up row of any edge.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    """
    self._check_fitted()
    return torch.stack(
      [pair.fitted_logpdf() for row in self.pair_copulas for pair in row]
    ).sum(dim=0)

  def _fitted_directions(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Every edge's two out-of-fold log densities, one row per edge."""
    directions = [
      pair.fitted_logpdf_by_direction()
      for row in self.pair_copulas
      for pair in row
    ]
    return (
      torch.stack([forward for forward, _ in directions]),
      torch.stack([reverse for _, reverse in directions]),
    )

  def fitted_logpdf_by_direction(
    self,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pairs' fitted averages, and every edge's two directional densities.

    :meth:`logpdf_by_direction` at the rows the vine was fitted on and out of
    fold. Every tree's pseudo-observations are those the fit read, which do
    not depend on how a pair's density is formed, so each edge's two
    directions are read at the same inputs as the averages. The product of
    the directions :meth:`sample_along_order` inverts,
    ``u_given_v.sum(dim=0)``, is then the density of those draws at each
    fitted row; for a chronological backend, its one-step-ahead density.

    Returns
    -------
    pair_average : torch.Tensor, shape (n,)
        :meth:`fitted_pair_average_logpdf`, bit for bit.
    v_given_u : torch.Tensor, shape (n_edges, n)
        Each edge's ``log f(second | first)``, the edges ordered as in
        :meth:`logpdf_by_direction`.
    u_given_v : torch.Tensor, shape (n_edges, n)
        Each edge's ``log f(first | second)``.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    """
    average = self.fitted_pair_average_logpdf()
    v_given_u, u_given_v = self._fitted_directions()
    return average, v_given_u, u_given_v

  def _logpdf(self, u: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
    """The log density of the equal-weight mixture over the drawing orders.

    The hook every public density goes through -- :meth:`logpdf`, :meth:`pdf`
    and what sums them, ``loglik``, ``aic`` and ``bic`` -- so overriding it
    here leaves none of them on the inherited product of the pairs' averages.
    ``u`` arrives prepared.
    """
    self._check_order_mixture(
      "RosenblattVinecop's density", "pair_average_logpdf"
    )
    _, v_given_u, u_given_v = self._directions(u, x)
    return self.mix_orders(v_given_u, u_given_v)

  def pair_average_logpdf(
    self,
    u: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """The log of the product of the pairs' own densities.

    Each pair's density is the average of its two directions
    (:meth:`~npcc.core.bicop.RosenblattBicop.pdf`), Sinkhorn projection
    included when the pair has one. Multiplying those averages over the edges
    is in general **not a density** for ``d >= 3``: an average does not have
    uniform margins, and the h-functions are not its conditional distribution
    functions, so its integral differs from one. :meth:`logpdf` averages over
    the drawing orders instead, reads the same regressions, and is a density.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Pseudo-observations.
    x : torch.Tensor, shape (n, p), or None, optional
        External covariates.

    Returns
    -------
    torch.Tensor, shape (n,)
        The log of the product at each point, on the vine's device and in its
        dtype.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    """
    if self.trunc_lvl:
      self._check_fitted()
    u_p = self._prep_args(u, "pair_average_logpdf")
    x_p = prepare_covariates(self, x, int(u_p.shape[0]))
    return super()._logpdf(u_p, x_p)

  def _directions(
    self, u: torch.Tensor, x: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:meth:`logpdf_by_direction` at prepared points and covariates."""
    self._check_fitted()
    sinks: list[list[list[tuple[torch.Tensor, torch.Tensor]]]] = [
      [[] for _ in row] for row in self.pair_copulas
    ]
    view = copy(self)
    view.pair_copulas = [
      [pair._recording(sink) for pair, sink in zip(row, row_sinks, strict=True)]
      for row, row_sinks in zip(self.pair_copulas, sinks, strict=True)
    ]
    # The inherited cascade, which multiplies the pairs' averages; this
    # class's own hook reads the directions through here.
    average = super(RosenblattVinecop, view)._logpdf(u, x)
    recorded = [sink for row in sinks for sink in row]
    if any(len(sink) != 1 for sink in recorded):
      raise RuntimeError(
        "RosenblattVinecop.logpdf_by_direction must see one density per "
        f"edge; got {[len(sink) for sink in recorded]} evaluations."
      )
    v_given_u = torch.log(torch.stack([sink[0][0] for sink in recorded]))
    u_given_v = torch.log(torch.stack([sink[0][1] for sink in recorded]))
    return average, v_given_u, u_given_v

  def logpdf_by_direction(
    self,
    u: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pairs' averages, and every edge's two directional log densities.

    Each pair has two directional densities (see
    :meth:`~npcc.core.bicop.RosenblattBicop.pdf_by_direction`). A product
    taking one direction per edge is a density when the directions follow a
    valid order in which the variables can be drawn:
    :meth:`sample_along_order` and :meth:`inverse_rosenblatt` invert every
    edge's first argument given its second, so the product of those
    directions, ``u_given_v.sum(dim=0)``, is the density of those draws.
    :meth:`peeling_directions` picks the directions of another order, and
    :meth:`mix_orders` averages over all of them, which is :meth:`logpdf`.

    One evaluation gives all three: the cascade is
    :meth:`pair_average_logpdf`'s own, each pair recording the two directional
    densities its average was made of. The directional densities are read
    before any Sinkhorn projection.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Pseudo-observations.
    x : torch.Tensor, shape (n, p), or None, optional
        External covariates.

    Returns
    -------
    pair_average : torch.Tensor, shape (n,)
        :meth:`pair_average_logpdf`, bit for bit.
    v_given_u : torch.Tensor, shape (n_edges, n)
        Each edge's ``log f(second | first)``: its second pair argument
        given its first, conditioning set and covariates. The edges run tree
        by tree, and edge by edge within a tree, as :meth:`peeling_directions`
        orders them.
    u_given_v : torch.Tensor, shape (n_edges, n)
        Each edge's ``log f(first | second)``.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    """
    u_p = self._prep_args(u, "logpdf_by_direction")
    x_p = prepare_covariates(self, x, int(u_p.shape[0]))
    return self._directions(u_p, x_p)

  def _edges(self) -> list[_Edge]:
    """Every edge's variables, in :meth:`logpdf_by_direction`'s order."""
    s = self.structure
    edges: list[_Edge] = []
    for tree in range(self.trunc_lvl):
      for edge in range(self.d - tree - 1):
        edges.append(
          _Edge(
            first=int(self.order[edge]),
            second=int(s.struct_array(tree, edge)),
            given=frozenset(int(s.struct_array(t, edge)) for t in range(tree)),
          )
        )
    return edges

  def peeling_directions(
    self, removal: Sequence[int] | None = None
  ) -> torch.Tensor:
    """Which direction each edge's density takes along a removal order.

    A vine's variables can be drawn in several orders. Read backward, an
    order removes one variable at a time, each a conditioned variable of no
    remaining edge's conditioning set; the edges it removes with it are those
    it is conditioned in, and each contributes the density of the removed
    variable given its partner. Along such an order the product of the
    chosen directions integrates to one, as a conditional density is
    integrated out at each step.

    Parameters
    ----------
    removal : sequence of int, or None, optional
        The variables, labeled as in :attr:`order`, in the order they are
        removed: the reverse of the order they are drawn in. ``None`` is the
        structure's own, that of :meth:`sample_along_order`, which removes
        ``order[0]`` first.

    Returns
    -------
    torch.Tensor, shape (n_edges,), dtype bool
        ``True`` where an edge takes ``u_given_v`` of
        :meth:`logpdf_by_direction`, its first argument given its second;
        ``False`` where it takes ``v_given_u``.

    Raises
    ------
    ValueError
        If ``removal`` is not a permutation of the variables, or removes a
        variable while an edge it does not belong to still conditions on it.
    """
    order = [int(v) for v in self.order]
    removal = order if removal is None else [int(v) for v in removal]
    if sorted(removal) != sorted(order):
      raise ValueError(
        f"removal must be a permutation of the variables {sorted(order)}; "
        f"got {removal}"
      )
    edges = self._edges()
    reverse = [False] * len(edges)
    remaining = set(range(len(edges)))
    for variable in removal:
      mine = {
        i for i in remaining if variable in (edges[i].first, edges[i].second)
      }
      remaining -= mine
      blocking = [i for i in remaining if variable in edges[i].given]
      if blocking:
        raise ValueError(
          f"removal must remove a variable no remaining edge conditions on; "
          f"got {variable} in {removal}, still in the conditioning set of "
          f"edge {edges[blocking[0]]}"
        )
      for i in mine:
        reverse[i] = edges[i].first == variable
    return torch.tensor(reverse, dtype=torch.bool)

  def alternate_removal(self) -> list[int]:
    """The removal order opposite to the structure's own at every step.

    A vine on the variables not yet removed has one edge in its last tree,
    and either of that edge's conditioned variables can be removed next.
    :meth:`sample_along_order` removes the one it draws last; this removes
    the one it draws first, then repeats on the vine that is left. It is a
    valid order for :meth:`peeling_directions`, and differs from the
    structure's own wherever the vine has a choice, so the product of its
    directions is a second normalized density of the same pairs.

    Returns
    -------
    list of int
        The variables in the order they are removed, labeled as in
        :attr:`order`.

    Raises
    ------
    ValueError
        If the vine is truncated, so that its last tree has no single edge.
    """
    if self.trunc_lvl != self.d - 1:
      raise ValueError(
        f"alternate_removal must be given an untruncated vine; got "
        f"trunc_lvl {self.trunc_lvl} on {self.d} variables."
      )
    # `sample_along_order` draws the variable at position d - 1 of the order
    # first and removes the one at position 0 first.
    position = {int(v): k for k, v in enumerate(self.order)}
    edges = self._edges()
    remaining = set(range(len(edges)))
    variables = set(position)
    removal: list[int] = []
    while remaining:
      top = edges[max(remaining, key=lambda i: len(edges[i].given))]
      variable = max(top.first, top.second, key=position.__getitem__)
      removal.append(variable)
      variables.discard(variable)
      remaining = {
        i
        for i in remaining
        if variable not in (edges[i].first, edges[i].second)
      }
    removal.extend(sorted(variables, key=position.__getitem__))
    # Refuses an order that is not valid, which the rule above never makes.
    self.peeling_directions(removal)
    return removal

  def mix_orders(
    self, v_given_u: torch.Tensor, u_given_v: torch.Tensor
  ) -> torch.Tensor:
    """The log density of the equal-weight mixture over every removal order.

    An untruncated vine on ``d`` variables has ``2 ** (d - 1)`` valid
    removal orders (:meth:`peeling_directions`): at each step either
    conditioned variable of the remaining vine's last edge can go. Each
    order's product of directions is normalized, so their mean is too, and
    it reads both directions of every pair without fitting anything.

    **Recursion.** Edge ``e`` with conditioned variables ``a`` and ``b`` and
    constraint set ``S`` heads the sub-vine on ``S``; removing ``a`` first
    takes away the sub-vine's edges ``a`` is conditioned in, each giving
    the density of ``a`` given its partner, and leaves the sub-vine on
    ``S - {a}``, which a parent edge of ``e`` heads. Half the orders of
    ``S`` start with ``a``, so the mixture over them is

    ``f_S = (g_a f_{S - {a}} + g_b f_{S - {b}}) / 2``,

    with ``g_a`` that product and ``f`` of one variable equal to one. It is
    computed tree by tree in log space, and the last edge's is the
    mixture over the whole vine. A first tree's edge gives its pair's
    averaged density.

    Parameters
    ----------
    v_given_u : torch.Tensor, shape (n_edges, ...)
        Each edge's ``log f(second | first)``, the edges ordered as in
        :meth:`logpdf_by_direction`, which returns it.
    u_given_v : torch.Tensor, shape (n_edges, ...)
        Each edge's ``log f(first | second)``, of ``v_given_u``'s shape.

    Returns
    -------
    torch.Tensor, shape (...)
        The mixture's log density at every point, on the inputs' device and
        in their dtype; ``nan`` wherever an edge's density is.

    Raises
    ------
    ValueError
        If the vine is truncated, whose removal orders are not those of the
        recursion, or the directions do not hold one row per edge.
    """
    if self.trunc_lvl != self.d - 1:
      raise ValueError(
        f"mix_orders must be given an untruncated vine; got trunc_lvl "
        f"{self.trunc_lvl} on {self.d} variables."
      )
    edges = self._edges()
    if (
      v_given_u.shape != u_given_v.shape
      or v_given_u.dim() < 1
      or v_given_u.shape[0] != len(edges)
    ):
      raise ValueError(
        f"mix_orders must be given two directions of shape ({len(edges)}, "
        f"...), one row per edge; got {tuple(v_given_u.shape)} and "
        f"{tuple(u_given_v.shape)}"
      )
    constraint = [edge.given | {edge.first, edge.second} for edge in edges]
    log_half = math.log(0.5)
    mixed: dict[frozenset[int], torch.Tensor] = {}
    # `_edges` runs tree by tree, so both parents of an edge come before it.
    for i, edge in enumerate(edges):
      inside = [j for j in range(i + 1) if constraint[j] <= constraint[i]]
      terms = []
      for removed in (edge.first, edge.second):
        removed_with = [
          u_given_v[j] if edges[j].first == removed else v_given_u[j]
          for j in inside
          if removed in (edges[j].first, edges[j].second)
        ]
        rest = constraint[i] - {removed}
        log_term = torch.stack(removed_with).sum(dim=0)
        if len(rest) > 1:
          log_term = log_term + mixed[rest]
        terms.append(log_term)
      mixed[constraint[i]] = torch.logaddexp(terms[0], terms[1]) + log_half
    return mixed[constraint[-1]]

  def removal_orders(
    self, indices: Sequence[int] | None = None
  ) -> list[list[int]]:
    """The orders in which the variables can be removed.

    The ``2 ** (d - 1)`` orders :meth:`logpdf` averages over: at each step
    either conditioned variable of the remaining vine's last edge goes, and
    the last variable goes alone. An order's index spells its choices in
    binary, the first step's as the highest bit, with ``0`` for the variable
    the structure's own order removes first. Order ``0`` is therefore that of
    :meth:`sample_along_order`, and any one is found without the others.

    Parameters
    ----------
    indices : sequence of int, or None, optional
        The orders to return, in this order; ``None`` for all of them.

    Returns
    -------
    list of list of int
        The orders, each the variables labeled as in :attr:`order`, in the
        order they are removed.

    Raises
    ------
    ValueError
        If the vine is truncated, so that its last tree has no single edge, or
        an index is not in ``[0, 2 ** (d - 1))``.
    """
    if self.trunc_lvl != self.d - 1:
      raise ValueError(
        f"removal_orders must be given an untruncated vine; got trunc_lvl "
        f"{self.trunc_lvl} on {self.d} variables."
      )
    position = {int(v): k for k, v in enumerate(self.order)}
    # The two variables that can go first from the sub-vine an edge heads, by
    # that sub-vine's variables.
    choices = {
      edge.given | {edge.first, edge.second}: sorted(
        (edge.first, edge.second), key=position.__getitem__
      )
      for edge in self._edges()
    }
    steps = self.d - 1
    orders: list[list[int]] = []
    for index in range(2**steps) if indices is None else indices:
      if not 0 <= index < 2**steps:
        raise ValueError(
          f"indices must lie in [0, {2**steps}), one per removal order; got "
          f"{index}"
        )
      remaining = frozenset(position)
      order: list[int] = []
      for step in reversed(range(steps)):
        variable = choices[remaining][index >> step & 1]
        order.append(variable)
        remaining -= {variable}
      orders.append([*order, *remaining])
    return orders

  def reordered(self, removal: Sequence[int]) -> RosenblattVinecop:
    """The same vine, relabeled so that ``removal`` is its own order.

    The structure is rewritten with ``removal`` as its order, so that every
    edge's first argument is the variable it removes, and each pair is moved
    onto its new slot, its arguments swapped
    (:meth:`~npcc.core.RosenblattBicop.flip`) where the removed variable was
    its second. Each pair keeps the order of the conditioning values it was
    fitted on, so a non-simplified vine evaluates every pair on the columns
    it was estimated with. The relabeled vine is the same model: its
    :meth:`logpdf` is this one's. Its :meth:`sample_along_order` and
    :meth:`inverse_rosenblatt` draw from the density of ``removal``'s
    directions (:meth:`peeling_directions`), which its own
    :meth:`logpdf_by_direction` returns as ``u_given_v.sum(dim=0)``.

    Parameters
    ----------
    removal : sequence of int
        A valid removal order, the variables labeled as in :attr:`order`.

    Returns
    -------
    RosenblattVinecop
        A vine sharing this one's pairs, on this one's device and context.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    ValueError
        If the vine is truncated, or ``removal`` is not a valid removal
        order.
    """
    if not any(self.pair_copulas):
      raise RuntimeError(
        "RosenblattVinecop must be fitted before it is reordered; call fit."
      )
    if self.trunc_lvl != self.d - 1:
      raise ValueError(
        f"reordered must be given an untruncated vine; got trunc_lvl "
        f"{self.trunc_lvl} on {self.d} variables."
      )
    removal = [int(v) for v in removal]
    # Refuses a permutation that is not a valid removal order.
    self.peeling_directions(removal)
    edges = self._edges()
    slot = {
      (frozenset((e.first, e.second)), e.given): i for i, e in enumerate(edges)
    }
    order = [int(v) for v in self.order]
    tree_of = [len(e.given) for e in edges]
    edge_of = [
      i - sum(self.d - 1 - t for t in range(tree_of[i]))
      for i in range(len(edges))
    ]
    remaining = set(range(len(edges)))
    struct: list[list[int]] = [[] for _ in range(self.d - 1)]
    pairs: list[list[RosenblattBicop]] = [[] for _ in range(self.d - 1)]
    cond_order: dict[tuple[int, int], tuple[int, ...]] = {}
    for column, variable in enumerate(removal[:-1]):
      mine = sorted(
        (i for i in remaining if variable in (edges[i].first, edges[i].second)),
        key=tree_of.__getitem__,
      )
      remaining -= set(mine)
      given: frozenset[int] = frozenset()
      for tree, i in enumerate(mine):
        edge = edges[i]
        partner = edge.second if edge.first == variable else edge.first
        if tree_of[i] != tree or edge.given != given:
          raise ValueError(
            f"reordered must be given a removal order whose edges chain "
            f"tree by tree; got {removal}"
          )
        struct[tree].append(partner)
        pair = self.pair_copulas[tree][edge_of[i]]
        pairs[tree].append(pair if edge.first == variable else pair.flip())
        fitted = self._cond_positions(tree, edge_of[i])
        cond_order[tree, column] = tuple(order[c] for c in fitted)
        given = given | {partner}
    structure = RVineStructure.from_struct_array(removal, struct)
    vine = RosenblattVinecop(
      pairs, structure, var_types=self.var_types, context=self._context
    )
    vine._set_cond_order(cond_order)
    if {
      (frozenset((e.first, e.second)), e.given) for e in vine._edges()
    } != set(slot):
      raise ValueError(
        f"reordered must keep the vine's edges; got another vine for {removal}"
      )
    return vine

  def order_inverse_rosenblatt(
    self,
    w: torch.Tensor,
    /,
    *,
    orders: torch.Tensor,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Each point's inverse Rosenblatt transform along its own removal order.

    Point ``i`` is drawn along order ``orders[i]`` of :meth:`removal_orders`
    by that order's :meth:`reordered` vine: its first variable is its level,
    and each next one inverts that variable's conditional distribution given
    those drawn before it, in the directions the order takes. Column ``j``
    of ``w`` is the level of variable ``j + 1`` whatever the order, as in
    :meth:`inverse_rosenblatt`, so order ``0``, the structure's own, gives
    :meth:`inverse_rosenblatt`'s draws: bit for bit when every point takes
    it, and up to rounding otherwise, its points then forming a smaller
    cascade. With ``w`` uniform and ``orders``
    uniform on the ``2 ** (d - 1)`` orders, independently, the draws have
    :meth:`logpdf`'s density; that is :meth:`sample`.

    The points of one order are drawn in one cascade, so the cost grows with
    the number of distinct orders among ``orders``. Inside
    :func:`~npcc.forecast_at`, each forecasts its own row.

    Parameters
    ----------
    w : torch.Tensor, shape (n, d)
        Independent uniforms.
    orders : torch.Tensor, shape (n,), dtype int
        Each point's index into :meth:`removal_orders`.
    x : torch.Tensor, shape (n, p), or None, optional
        External covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n, d)
        The draws, on the vine's device and in its dtype.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    ValueError
        If the vine is truncated, ``w`` is not ``(n, d)``, ``orders`` is not
        one index of an order per point, or ``x`` does not hold one row per
        point.
    """
    k = 2 ** (self.d - 1)
    w_t = self._prep(w)
    if w_t.dim() != 2 or w_t.shape[1] != self.d:
      raise ValueError(
        f"order_inverse_rosenblatt must be given levels of shape (n, "
        f"{self.d}); got {tuple(w_t.shape)}"
      )
    n = int(w_t.shape[0])
    which = torch.as_tensor(orders, device=self._device)
    if (
      which.shape != (n,)
      or which.is_floating_point()
      or which.is_complex()
      or (n and (int(which.min()) < 0 or int(which.max()) >= k))
    ):
      raise ValueError(
        f"orders must be one integer in [0, {k}) per point, shape ({n},); "
        f"got shape {tuple(which.shape)} and dtype {which.dtype}"
      )
    x_t = None if x is None else self._prep(x)
    if x_t is not None and int(x_t.shape[0]) != n:
      raise ValueError(
        f"order_inverse_rosenblatt must be given one covariate row per "
        f"point; got {int(x_t.shape[0])} rows for {n} points"
      )
    out = torch.empty((n, self.d), dtype=torch.float64, device=self._device)
    drawn = [int(j) for j in torch.unique(which)]
    for j, removal in zip(drawn, self.removal_orders(drawn), strict=True):
      rows = which == j
      # Inside `forecast_at`, each point forecasts its own row; one order
      # draws only some of them.
      with restricted_rows(rows):
        out[rows] = self.reordered(removal).inverse_rosenblatt(
          w_t[rows], x=None if x_t is None else x_t[rows]
        )
    return out

  def sample(
    self,
    n: int,
    *,
    qrng: bool = False,
    num_threads: int = 1,
    seeds: Sequence[int] | None = None,
    x: torch.Tensor | None = None,
    batched: bool | None = None,
    allocation: Literal["random", "stratified"] = "random",
  ) -> torch.Tensor:
    """Draw from the equal-weight mixture over every drawing order.

    The draws of :meth:`logpdf`'s density: draw ``i`` is made along one order
    of :meth:`removal_orders` by :meth:`order_inverse_rosenblatt`, at
    covariate row ``x[i]``. Under ``"random"`` allocation each draw's order is
    uniform on the ``2 ** (d - 1)`` orders, independently of every other
    draw, so the draws are independent draws of the mixture. Under
    ``"stratified"``, draw ``i`` takes order ``i mod 2 ** (d - 1)``: each
    order then holds its share of the draws up to one, a stratified sample of
    the mixture whose draws are not independent, since their orders are not.

    **Base uniforms.** One ``(n, d + 1)`` block on the vine's device: column
    ``0`` picks each random order, the others are the levels. Both allocations
    read the same levels.

    **Cost.** One cascade per distinct order drawn, so up to
    ``min(n, 2 ** (d - 1))`` of them, each evaluating every pair: at
    ``d = 10`` a large sample takes 512 times the backend calls of
    :meth:`sample_along_order`, whose draws follow one order's density alone.

    Overrides the inherited sampler, which draws along one order and offers
    no hook for the choice of another; it has no raw leaf to leave behind.

    Parameters
    ----------
    n : int
        The number of draws.
    qrng : bool, default=False
        Draw the base uniforms quasi-randomly.
    num_threads : int, default=1
        Accepted for parity with the base; ignored.
    seeds : sequence of int, or None, optional
        Seeds of the draw, the first seeding a pseudo-random one; ``None``
        draws from fresh entropy.
    x : torch.Tensor, shape (n, p), or None, optional
        One covariate row per draw.
    batched : bool, or None, optional
        Accepted for parity with the base; ignored, a Rosenblatt pair having
        no batched cascade.
    allocation : {"random", "stratified"}, default="random"
        How the draws are spread over the orders.

    Returns
    -------
    torch.Tensor, shape (n, d)
        The draws, on the vine's device.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    ValueError
        If the vine is truncated, a pair projects its density, ``allocation``
        is neither, or ``x`` does not hold ``n`` rows.
    """
    del num_threads, batched
    if allocation not in ("random", "stratified"):
      raise ValueError(
        f"allocation must be 'random' or 'stratified'; got {allocation!r}"
      )
    self._check_order_mixture("RosenblattVinecop.sample", "sample_along_order")
    x_t = prepare_covariates(self, x, n)
    k = 2 ** (self.d - 1)
    base = self._draw_uniform((n, self.d + 1), qrng=qrng, seeds=seeds or ())
    if allocation == "random":
      orders = torch.clamp((base[:, 0] * k).long(), max=k - 1)
    else:
      orders = torch.arange(n, device=self._device) % k
    return self.order_inverse_rosenblatt(base[:, 1:], orders=orders, x=x_t)

  def sample_along_order(
    self,
    n: int,
    *,
    qrng: bool = False,
    seeds: Sequence[int] | None = None,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Draw along the structure's own order, reading one direction per pair.

    :meth:`inverse_rosenblatt` of ``(n, d)`` base uniforms, in one cascade.
    The draws have the density of that order's directions,
    ``u_given_v.sum(dim=0)`` of :meth:`logpdf_by_direction`, which reads one
    of the two regressions of each pair. It is one term of the mixture
    :meth:`logpdf` averages and :meth:`sample` draws from, not the mixture.

    Parameters
    ----------
    n : int
        The number of draws.
    qrng : bool, default=False
        Draw the base uniforms quasi-randomly.
    seeds : sequence of int, or None, optional
        Seeds of the draw, the first seeding a pseudo-random one; ``None``
        draws from fresh entropy.
    x : torch.Tensor, shape (n, p), or None, optional
        One covariate row per draw.

    Returns
    -------
    torch.Tensor, shape (n, d)
        The draws, on the vine's device.
    """
    return super().sample(
      n, qrng=qrng, seeds=None if seeds is None else list(seeds), x=x
    )

  def get_pair_copula(
    self,
    tree: int,
    edge: int,
  ) -> RosenblattBicop:
    """Return the pair copula at a tree and edge position."""
    return self.pair_copulas[tree][edge]

  def set_pair_copulas(
    self,
    pair_copulas: Sequence[Sequence[BicopLike[torch.Tensor] | _TrainingPair]],
  ) -> None:
    """Install pair copulas produced by the inherited fit engine."""
    self._install_pairs(pair_copulas)
    # The pairs change here without the structure changing, which is the case
    # `_bind_vine` does not cover, so the base asks an implementation to drop
    # anything it memoized from them -- and names the hook rather than the
    # attribute behind it. Nothing here memoizes the pairs: this vine does not
    # override `_build_batched`, so no batched state is ever built. The
    # call is the contract.
    self._invalidate_batched()

  def _sample_uniform(
    self,
    n: int,
    qrng: bool,
    seeds: list[int],
  ) -> torch.Tensor:
    """Draw the base uniforms of the inherited one-order samplers."""
    return self._draw_uniform((n, self.d), qrng=qrng, seeds=seeds)
