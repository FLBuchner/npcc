"""Vines of Rosenblatt pair copulas, and the structures they are fitted on.

A vine is fitted along a structure it is given. Two functions choose one from
copula-scale data, as the structure mixture of
:class:`~npcc.core.mixture.RosenblattMixture` does: :func:`select_structure`
runs Dissmann's algorithm, and :func:`weighted_random_structure` draws random
spanning trees that favor strongly dependent pairs. Both pool the data over
the covariates and fit nonparametric (TLL) pair copulas to score edges.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Self, cast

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
from pyvinecopulib.core.extend import to_numpy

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
        The structure. Required: a Rosenblatt pair has no ``flip``, which
        selection needs; choose one with :func:`select_structure`.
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
        f"{cls.__name__}.from_data must be given a structure: a Rosenblatt "
        "pair has no flip, which selection needs. Pass "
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

  def fitted_logpdf(self) -> torch.Tensor:
    """The copula log-density at each fitted row, out of fold.

    The sum over the edges of each pair's
    :meth:`~npcc.core.bicop.RosenblattBicop.fitted_logpdf`, at the rows the
    vine was fitted on: every edge's density at that row's own
    pseudo-observations, read off backends that did not have them in their
    context. For a chronological backend this is the one-step-ahead log
    density of the copula, each edge's forecast issued from the rows before.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` at a gap or warm-up row of any
        edge.

    Raises
    ------
    RuntimeError
        If the vine has not been fitted.
    """
    pairs = [pair for row in self.pair_copulas for pair in row]
    if not pairs:
      raise RuntimeError(
        "RosenblattVinecop must be fitted before it is evaluated; call fit."
      )
    return torch.stack([pair.fitted_logpdf() for pair in pairs]).sum(dim=0)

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
    """Draw base uniforms for inherited vine sampling."""
    return self._draw_uniform((n, self.d), qrng=qrng, seeds=seeds)
