"""Rosenblatt conditional bivariate copula.

**Approach.** A bivariate copula density factorizes through the Rosenblatt
construction. Conditioning on covariates ``X`` and using the uniform-margin
property of the copula scale ``U``::

    c(u, v | x) = f_{V | U, X}(v | u, x).

So estimating a *conditional bivariate copula density* reduces to estimating a
*univariate conditional density*, which is what a
:class:`~npcc.core.margin.ConditionalMargin` backend provides. The features
fed to the inner regressor are::

    W = [g(u), x]    (when predicting V | U, X)

so the inner backend sees the conditioning copula score and the covariates
side by side. ``g`` is the controls'
:attr:`~npcc.core.controls.FitControlsRosenblattBicop.feature_transform`: the
identity by default, or a map of the unit interval onto the real line, such
as probit's ``Phi^{-1}``. It reaches the copula score alone, never ``x``.

**Pluggable backend.** The inner conditional-density estimator is any
registered backend (see :mod:`npcc.core.registry`), named in the fit controls
as :attr:`~npcc.core.controls.FitControlsRosenblattBicop.backend`:
``"tabpfn-quantiles"`` (the default) reads TabPFN's quantiles, and the rest
are behind extras. Every backend is a quantile table read through the same
:class:`~npcc.core.margin.ConditionalMargin`, and :class:`RosenblattBicop`
reads only its ``fit`` / ``pdf`` / ``cdf`` / ``icdf`` / ``pdf_grid`` /
``cdf_grid`` surface, so it is otherwise backend-agnostic.

**Symmetric averaging.** A single Rosenblatt direction is ordering-dependent:
it satisfies ``int c(u, v | x) dv = 1`` by construction but generally not
``int c(u, v | x) du = 1``. To reduce that directional bias the estimator
always fits both directions and averages them::

    c(u, v | x) =
        0.5 * f_{V | U, X}(v | u, x)
      + 0.5 * f_{U | V, X}(u | v, x).

:meth:`RosenblattBicop.sample` draws from that average: each draw follows one
of the two directions, chosen at random.

Averaging still does not impose exact uniform copula margins. Where those are
required, the optional Sinkhorn projection does, on a copula-scale midpoint grid
of ``projection_grid_size`` cells per axis: :meth:`RosenblattBicop.pdf_grid`
applies it to the evaluated grid directly, while pointwise
:meth:`RosenblattBicop.pdf` computes the correction on the internal projection
grid and interpolates it back to the queried points.

**Plotting.** :class:`RosenblattBicop` is a ``BicopBase``, so it inherits
``plot`` and needs no adapter. The inherited implementation manufactures a
NumPy evaluation grid, which ``_prep`` brings onto this estimator's dtype and
device before the Cartesian-grid fast path evaluates it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import copy
from typing import NamedTuple, Self

import torch
from pyvinecopulib.core import BicopBase, ControlsLike
from pyvinecopulib.core.extend import (
  covariate_row,
  prepare_covariates,
  to_numpy,
)
from pyvinecopulib.utils import ghalton, wdm

from npcc.core._forecast import restricted_rows
from npcc.core._interp import interp
from npcc.core._placement import TensorPlacement
from npcc.core._transform import TRANSFORMS
from npcc.core._trim import check_open_unit, spread_gaps
from npcc.core.controls import FitControlsRosenblattBicop, bicop_controls
from npcc.core.margin import ConditionalMargin, QuantileTableConfig
from npcc.core.registry import create_backend


class _ProjectionGrids(NamedTuple):
  """What a Sinkhorn projection needs that does not depend on its iterations.

  Held together so the inner-backend grid evaluation behind ``density`` can be
  paid for once and reused across iteration counts.
  """

  u_grid: torch.Tensor
  v_grid: torch.Tensor
  wu: torch.Tensor
  wv: torch.Tensor
  x_inverse: torch.Tensor
  density: torch.Tensor


def _reject_discrete(var_types: Sequence[str] | None) -> None:
  """Refuse a variable-type declaration this estimator cannot honor.

  A pair declared discrete reads the four-column layout and answers with
  difference quotients of its distribution function. This estimator's ``cdf``
  is a trapezoidal integration of an inner conditional density, so differencing
  it would return a plausible number from a model that estimates no atom at
  all -- which is why the refusal is here rather than left to the
  ``_cdf_raw``-is-missing guard upstream applies to a pair with no ``cdf``.

  Parameters
  ----------
  var_types : sequence of str, or None
      The two variable types, ``"c"`` or ``"d"``; ``None`` means continuous.

  Returns
  -------
  None

  Raises
  ------
  ValueError
      If either type is discrete.
  """
  if var_types is None or all(t == "c" for t in var_types):
    return

  raise ValueError(
    "RosenblattBicop must model continuous pairs; got "
    f"var_types={list(var_types)}. Its inner backends estimate a conditional "
    "density rather than an atom's probability, so put a Bicop or a "
    "TorchTllBicop on a discrete edge."
  )


def _sinkhorn_project(
  density: torch.Tensor,
  wu: torch.Tensor,
  wv: torch.Tensor,
  n_iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute Sinkhorn row and column scaling factors in log domain.

  Performs iterative proportional fitting (IPF) to project the density
  matrix onto the space of densities with marginal constraints
  ``int c(u, v) dv = 1`` and ``int c(u, v) du = 1`` under the quadrature
  with weights ``wu`` and ``wv``.

  The output scalings ``r`` and ``s`` satisfy:
  - Row constraint: ``(density * s[j] * wv[j]).sum() ~ 1 / wu[i]`` for row i.
  - Col constraint: ``(density * r[i] * wu[i]).sum() ~ 1 / wv[j]`` for col j.

  Parameters
  ----------
  density
      Shape ``(m, n)`` — raw density matrix at grid points.
  wu
      Shape ``(m,)`` — quadrature weights for the u axis (rows).
  wv
      Shape ``(n,)`` — quadrature weights for the v axis (columns).
  n_iters
      Number of alternating normalization iterations.

  Returns
  -------
  r : torch.Tensor
      Shape ``(m,)`` — row scalings.
  s : torch.Tensor
      Shape ``(n,)`` — column scalings.
  """
  if n_iters <= 0:
    raise ValueError("n_iters must be positive.")

  m, n = density.shape
  tiny = torch.finfo(density.dtype).tiny

  # Work in log space to avoid underflow/overflow in repeated updates.
  log_density = torch.clamp(density, min=tiny).log()
  log_wu = torch.clamp(wu, min=tiny).log()
  log_wv = torch.clamp(wv, min=tiny).log()

  log_r = torch.zeros(m, dtype=density.dtype, device=density.device)
  log_s = torch.zeros(n, dtype=density.dtype, device=density.device)

  for _ in range(n_iters):
    # Row normalization: enforce sum_j density_ij * s_j * wv_j = 1.
    log_row_sums = torch.logsumexp(
      log_density + log_s[None, :] + log_wv[None, :],
      dim=1,
    )
    log_r = -log_row_sums

    # Column normalization: enforce sum_i density_ij * r_i * wu_i = 1.
    log_col_sums = torch.logsumexp(
      log_density + log_r[:, None] + log_wu[:, None],
      dim=0,
    )
    log_s = -log_col_sums

  r = torch.exp(log_r)
  s = torch.exp(log_s)

  return r, s


class RosenblattBicop(TensorPlacement, BicopBase[torch.Tensor]):
  """Rosenblatt conditional bivariate copula estimator.

  Parameters
  ----------
  controls : ControlsLike, or None, optional
      Backend and numerical configuration; see
      :class:`~npcc.core.controls.FitControlsRosenblattBicop`. ``None`` uses
      its defaults, which is what lets the inherited
      :meth:`~pyvinecopulib.core.BicopBase.from_data` construct one pair per
      vine edge with no arguments.

  Notes
  -----
  - The estimator fits both Rosenblatt directions and averages them to
    reduce directional bias (see the module docstring).
  - Public numerical methods accept and return torch tensors. Inputs are
    brought onto this estimator's dtype and device by ``_prep``, which is what
    lets the inherited plotting implementation hand it a NumPy grid.
  """

  # `BicopBase` defaults this to `False`, and `pair_eval` reads it *before*
  # the call -- so leaving the default makes every conditional evaluation
  # raise rather than reaching the leaves, which all declare `x`.
  supports_covariates: bool = True

  #: Where :meth:`pdf` leaves the two directional densities it averaged, one
  #: ``(v_given_u, u_given_v)`` entry per call; ``None`` keeps nothing. Only
  #: a view from :meth:`_recording` sets it.
  _directions: list[tuple[torch.Tensor, torch.Tensor]] | None = None

  def __init__(self, controls: ControlsLike | None = None) -> None:
    self._apply_controls(bicop_controls(controls))

  def _apply_controls(
    self,
    controls: FitControlsRosenblattBicop,
  ) -> None:
    """Apply fit controls and create fresh conditional estimators."""
    self.backend = controls.backend
    # `__post_init__` filled both in; the fallbacks narrow away the `None`
    # the declared types still carry, since that is what a caller may pass.
    self.quantile_table_config = (
      controls.quantile_table_config or QuantileTableConfig()
    )
    self.eps = controls.eps
    self.transform = controls.transform
    self.feature_transform = controls.feature_transform
    self._set_placement(controls.device)
    self.backend_kwargs = dict(controls.backend_kwargs or {})
    self.sinkhorn_iters = controls.sinkhorn_iters
    self.projection_grid_size = controls.projection_grid_size
    self.cdf_n_int = controls.cdf_n_int
    self.pit_folds = controls.pit_folds

    self.v_given_ux_: ConditionalMargin = self._make_distribution(
      controls.batch_size
    )
    self.u_given_vx_: ConditionalMargin = self._make_distribution(
      controls.batch_size
    )

    self.batch_size = self.v_given_ux_.batch_size

  def _reversed(self) -> Self:
    """Return a view sharing the fitted margins in opposite directions."""
    view = copy(self)
    view.v_given_ux_, view.u_given_vx_ = self.u_given_vx_, self.v_given_ux_
    return view

  def _flip_raw(self) -> Self:
    """The pair with its two arguments swapped.

    Every fitted quantity lives in the two directional regressions, so
    exchanging them exchanges the arguments: the swapped pair's ``hfunc1``
    is this pair's ``hfunc2``, its density at ``(v, u)`` this one's at
    ``(u, v)``. The regressions are shared, not copied.
    """
    return self._reversed()

  def _recording(self, sink: list[tuple[torch.Tensor, torch.Tensor]]) -> Self:
    """Return a view sharing the fitted margins that records its directions.

    Each density the view evaluates appends the two directional densities it
    averaged to ``sink``, read off the backend pass the average needs, so a
    caller can have both from one evaluation. The view computes everything
    else exactly as this pair does.
    """
    view = copy(self)
    view._directions = sink
    return view

  def _make_distribution(self, batch_size: int | None) -> ConditionalMargin:
    """Construct one conditional estimator from the active controls."""
    return create_backend(
      self.backend,
      transform=self.transform,
      quantile_table_config=self.quantile_table_config,
      eps=self.eps,
      device=self._device,
      batch_size=batch_size,
      backend_kwargs=self.backend_kwargs,
      pit_folds=self.pit_folds,
    )

  def _projection_axis(self) -> torch.Tensor:
    """The copula-scale axis the Sinkhorn projection is laid on.

    The midpoints of ``projection_grid_size`` equal cells of ``(0, 1)``,
    shared by both axes; the inner backends' ``pdf_grid`` evaluates the
    density on it in one forward pass per grid row.

    Midpoints, not the ends of the interval: a fitted backend extrapolates
    beyond its data, so its density on a row at ``u = eps`` sits in the far
    tail of its table and is orders of magnitude off. The scaling that row
    then receives is as large, and interpolating the scalings carries it to
    every query in the first cell.
    """
    m = self.projection_grid_size
    return (torch.arange(m, dtype=torch.float64, device=self._device) + 0.5) / m

  def _features(
    self, first_coord: torch.Tensor, x: torch.Tensor
  ) -> torch.Tensor:
    """Build the inner regressor's feature matrix ``[g(first_coord) | x]``.

    Every feature matrix either direction is fitted or evaluated on is built
    here, which is what keeps a fit and its evaluations on one feature scale.
    ``g`` is :attr:`feature_transform`, applied after the clamp at
    :attr:`eps` every copula argument receives. The identity skips both, so
    the default hands the regressor ``first_coord`` itself, bit for bit.
    """
    if self.feature_transform != "identity":
      clamped = torch.clamp(first_coord, self.eps, 1.0 - self.eps)
      first_coord = TRANSFORMS[self.feature_transform].forward(clamped)
    return torch.column_stack([first_coord, x])

  def _default_x(self, n: int) -> torch.Tensor:
    """Empty covariate matrix used when ``x`` is omitted."""
    return torch.empty((n, 0), dtype=torch.float64, device=self._device)

  def _prep_args(self, u: torch.Tensor) -> torch.Tensor:
    """Place ``u``, check its layout, and bring it into the open unit square.

    Overrides the inherited hook, which every evaluation member reaches
    through ``BicopBase._atoms``, so this is the single site the domain step
    runs at. Only the *domain* step departs: placement and layout stay
    upstream's ``_prep`` and ``_layout``, so this estimator refuses a shape
    with the library's own message. The clamp is the half that forces the
    override: upstream clamps at the working
    precision, about ``1e-10`` in ``float64``, where this estimator clamps at
    the caller's :attr:`eps`. The inner backends are fitted on ``logit(u)``,
    where those two are some ten units of feature space apart, so inheriting
    the narrower clamp would quietly move every near-boundary answer.

    The rejection is the other half; :mod:`npcc.core._trim` says why a value
    at ``{0, 1}`` is a defect here rather than a rounding artifact. Note what
    it does *not* reach: a vine clamps at its own entry points before the
    cascade builds anything, so a pair inside one never sees a boundary value
    whatever this does.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations.

    Returns
    -------
    torch.Tensor, shape (n, 2)
        Placed, checked and clamped strictly inside the unit square.
    """
    return check_open_unit(self._layout(self._prep(u)), self.eps, "u")

  def _covariates(
    self,
    x: torch.Tensor | None,
    n: int,
  ) -> torch.Tensor:
    """Place covariates, check the row alignment, and name the empty case.

    Placement and layout only, never the domain step: covariates are arbitrary
    reals rather than copula arguments, so they are brought onto this
    estimator's dtype and device but never clamped. That is the split
    :func:`pyvinecopulib.core.extend.prepare_covariates` draws, and whose
    row-alignment check this delegates to.

    What it adds over that function is the empty default. Upstream answers
    ``None`` for an absent ``x``; the inner regressors take a feature matrix,
    so an unconditional pair needs the ``(n, 0)`` block :meth:`_features`
    concatenates against.

    The layout is upstream's and is not widened here: ``(n,)`` is refused,
    because it says nothing about which axis is which. Reshaping a single
    covariate to ``(n, 1)`` is the producer's to do -- it computed ``n`` and so
    can state which axis is which, where this method knows only that it
    received a covariate.
    """
    if x is None:
      return self._default_x(n)

    x_t = self._prep(x)

    # For the layout and row-alignment check, and its message. `place`
    # short-circuits on a tensor `_prep` already placed, so this returns
    # `x_t` itself and no gradient is severed.
    prepare_covariates(self, x_t, n)

    return x_t

  def _prepare_x_row(self, x_row: torch.Tensor | None) -> torch.Tensor:
    """Place the single covariate row a grid query shares, and shape it.

    ``(p,)`` and ``(1, p)`` both mean one row, which is why
    :func:`pyvinecopulib.core.extend.covariate_row` accepts either where
    ``prepare_covariates`` refuses a one-dimensional ``x``: a single row is
    unambiguous, a row-aligned block of them is not. That function shapes but
    does not place, so ``_prep`` runs first.
    """
    if x_row is None:
      return self._default_x(1)

    return covariate_row(self._prep(x_row), name="x_row")

  def _prepare_grid_inputs(
    self,
    u_grid: torch.Tensor,
    v_grid: torch.Tensor,
    x_row: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place and validate copula grids and an optional shared covariate row."""
    return (
      check_open_unit(self._prep(u_grid).reshape(-1), self.eps, "u_grid"),
      check_open_unit(self._prep(v_grid).reshape(-1), self.eps, "v_grid"),
      self._prepare_x_row(x_row),
    )

  @staticmethod
  def _cell_weights(grid: torch.Tensor) -> torch.Tensor:
    """Quadrature weights for a sorted grid of ``(0, 1)``, one cell per node.

    Each node stands for the cell between the midpoints to its neighbors, the
    first reaching down to 0 and the last up to 1, so the weights sum to one:
    a density integrates over the whole unit interval rather than over the
    span of the grid. On a midpoint grid every weight is ``1 / m``.
    """
    inner = 0.5 * (grid[1:] + grid[:-1])
    edges = torch.cat([grid.new_zeros(1), inner, grid.new_ones(1)])
    return torch.diff(edges)

  def fit(
    self,
    u: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    var_types: list[str] | None = None,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Fit both Rosenblatt directions.

    A row of ``u`` with a missing value is a gap row: a step of a
    chronological series, which a time-series backend keeps in its history
    and a tabular one refuses. A row missing one score is missing both.

    Parameters
    ----------
    u
      Continuous bivariate pseudo-observations with shape ``(n, 2)``.
    controls
      Backend and numerical configuration. When omitted, the configuration
      currently stored on the object is retained.
    var_types
      Variable types supplied by pyvinecopulib. Refused unless both are
      continuous -- see :func:`_reject_discrete`.
    x
      Optional external covariates with shape ``(n, p)``.
    """
    # Before the fit rather than after it: the vine's engines declare an
    # edge's types on the pair only once it is fitted, so this is the first
    # place an atom is visible, and refusing here costs no backend call.
    _reject_discrete(var_types)

    if controls is not None:
      self._apply_controls(bicop_controls(controls))

    # `_apply_controls` may just have changed `eps`, which `_prep_args` reads.
    # A row missing either score is a gap for both directions.
    uv_t = spread_gaps(self._prep_args(u))
    u_t, v_t = uv_t[:, 0], uv_t[:, 1]
    x_t = self._covariates(x, uv_t.shape[0])

    self.v_given_ux_.fit(v_t, x=self._features(u_t, x_t))
    self.u_given_vx_.fit(u_t, x=self._features(v_t, x_t))

    return self

  def with_var_types(self, var_types: Sequence[str] = ("c", "c")) -> Self:
    """The same pair copula under different variable types.

    Overridden to refuse a discrete declaration, which is the door one arrives
    through: the vine's fit engines call this on a pair whose edge has an
    atom. It refuses only when a type *is* discrete -- the all-continuous call
    is the one ``continuous_of`` makes on every pair in the inverse-Rosenblatt
    cascade and in the density plot, and it must keep working.

    Parameters
    ----------
    var_types : sequence of str, default=("c", "c")
        The two types, ``"c"`` or ``"d"``.

    Returns
    -------
    RosenblattBicop
        This pair copula, the all-continuous declaration being a no-op.

    Raises
    ------
    ValueError
        If either type is discrete.
    """
    _reject_discrete(var_types)
    return super().with_var_types(var_types)

  def _pdf_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Conditional copula density ``c(u_i, v_i | x_i)``.

    The continuous leaf ``BicopBase.pdf`` dispatches to, so ``u`` arrives
    placed, checked and clamped and this must not prepare it again. The
    optional Sinkhorn projection runs here rather than in a public override,
    which is what keeps it on the paths that reach the pair through the base
    -- ``loglik``, ``plot``, and every vine cascade.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations in the open unit square.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        Density values.
    """
    iters = self.sinkhorn_iters
    return self._pdfs(u, self._covariates(x, u.shape[0]), [iters])[iters]

  def pdf_by_projection(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
    sinkhorn_iters: Sequence[int | None],
  ) -> dict[int | None, torch.Tensor]:
    """Densities at ``u`` under several Sinkhorn iteration counts.

    Answers the same question as setting :attr:`sinkhorn_iters` and calling
    :meth:`pdf` once per value, and is the reason to prefer this: the two
    inner-backend evaluations a projection needs -- the density at ``u``, and
    the density on the projection grid for each unique covariate row -- do not
    depend on the iteration count, so this pays for them once. Only the
    Sinkhorn iteration and its interpolation repeat, and neither reaches a
    backend. The one-value case is the same work as :meth:`pdf`.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.
    sinkhorn_iters : sequence of int or None
        The iteration counts to evaluate under. ``None`` means no projection.

    Returns
    -------
    dict
        One density of shape ``(n,)`` per distinct entry, keyed by it.
    """
    uv_t = self._prep_args(u)
    return self._pdfs(uv_t, self._covariates(x, uv_t.shape[0]), sinkhorn_iters)

  def _pdfs(
    self,
    uv: torch.Tensor,
    x: torch.Tensor,
    sinkhorn_iters: Sequence[int | None],
  ) -> dict[int | None, torch.Tensor]:
    """The density at prepared ``uv`` under each iteration count.

    Both inner-backend evaluations -- at the points, and on the projection
    grid once any count projects -- are paid for once and shared.
    """
    u, v = uv[:, 0], uv[:, 1]

    with torch.inference_mode():
      v_given_u, u_given_v = self._directional_pdfs(uv, x)
      if self._directions is not None:
        self._directions.append((v_given_u, u_given_v))
      unprojected = self._mean_density(v_given_u, u_given_v)

      out: dict[int | None, torch.Tensor] = {}
      grids: _ProjectionGrids | None = None
      for iters in dict.fromkeys(sinkhorn_iters):
        if iters is None:
          out[None] = unprojected
          continue
        if grids is None:
          grids = self._projection_grids(x)
        out[iters] = self._scale_by_projection(
          unprojected, u, v, grids, sinkhorn_iters=iters
        )

    return out

  def pdf_by_direction(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The two Rosenblatt directions' densities, whose average is :meth:`pdf`.

    Each direction alone is a valid estimate of ``c(u, v | x)``; the pair
    copula averages them, unprojected unless :attr:`sinkhorn_iters` is set.
    How far they disagree is the finite-sample incoherence the average hides,
    which is what this exposes for diagnostics.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    v_given_u : torch.Tensor, shape (n,)
        ``f_{V | U, X}(v | u, x)``.
    u_given_v : torch.Tensor, shape (n,)
        ``f_{U | V, X}(u | v, x)``.
    """
    uv_t = self._prep_args(u)
    x_t = self._covariates(x, uv_t.shape[0])
    with torch.inference_mode():
      return self._directional_pdfs(uv_t, x_t)

  @staticmethod
  def _mean_density(
    forward: torch.Tensor, reverse: torch.Tensor
  ) -> torch.Tensor:
    """Combine the two directional estimates before any projection."""
    return 0.5 * (forward + reverse)

  def _directional_pdfs(
    self, uv: torch.Tensor, x: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Both directions' densities at prepared ``uv`` and covariates."""
    u, v = uv[:, 0], uv[:, 1]
    return (
      self.v_given_ux_.pdf(v, x=self._features(u, x)),
      self.u_given_vx_.pdf(u, x=self._features(v, x)),
    )

  def _projection_grids(self, x: torch.Tensor) -> _ProjectionGrids:
    """Evaluate the density grid the Sinkhorn projection normalizes.

    The expensive half of a projection, and the half that does not depend on
    the iteration count: one batched inner-backend pass per *unique* covariate
    row.
    """
    axis = self._projection_axis()

    if x.shape[1] == 0:
      x_unique = x[:1]
      x_inverse = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    else:
      x_unique, x_inverse = torch.unique(x, dim=0, return_inverse=True)

    weights = self._cell_weights(axis)
    return _ProjectionGrids(
      u_grid=axis,
      v_grid=axis,
      wu=weights,
      wv=weights,
      x_inverse=x_inverse,
      density=self._unprojected_pdf_grids(axis, axis, x_unique),
    )

  @staticmethod
  def _scale_by_projection(
    c_unprojected: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    grids: _ProjectionGrids,
    *,
    sinkhorn_iters: int,
  ) -> torch.Tensor:
    """Scale a density by the projection its grids imply.

    The cheap half: Sinkhorn IPF over an already-evaluated grid, per unique
    covariate row, with no inner-backend pass at all.
    """
    out = torch.empty_like(c_unprojected)
    for x_idx in range(grids.density.shape[1]):
      mask = grids.x_inverse == x_idx
      if not torch.any(mask):
        continue

      r, s = _sinkhorn_project(
        grids.density[:, x_idx, :], grids.wu, grids.wv, sinkhorn_iters
      )

      r_interp = interp(u[mask], grids.u_grid, r)
      s_interp = interp(v[mask], grids.v_grid, s)

      out[mask] = c_unprojected[mask] * r_interp * s_interp

    return out

  def _unprojected_pdf_grids(
    self,
    u_grid: torch.Tensor,
    v_grid: torch.Tensor,
    x_unique: torch.Tensor,
  ) -> torch.Tensor:
    """Symmetric raw density grids for every unique covariate row at once.

    Returns shape ``(n_u, n_x, n_v)`` with ``out[i, k, j] = c(u_grid[i],
    v_grid[j] | x_unique[k])`` (Rosenblatt-symmetric, pre-Sinkhorn).

    Both Rosenblatt directions are evaluated with a single batched
    ``pdf_grid`` call each: the conditioning rows are the Cartesian
    product ``(grid, x_unique)``, so all ``n_x`` per-x grids share the
    forward passes instead of looping one inner call per unique x.  This
    is the main speed lever for the conditional Sinkhorn projection.
    """
    n_u, n_v, n_x = u_grid.shape[0], v_grid.shape[0], x_unique.shape[0]

    # V|U: conditioning rows (u_i, x_k) in u-major / x-minor order, so the
    # flat result reshapes to [u, x, v].
    features_vu = self._features(
      u_grid.repeat_interleave(n_x), x_unique.repeat(n_u, 1)
    )
    grid_vu = self.v_given_ux_.pdf_grid(v_grid, x=features_vu)
    grid_vu = grid_vu.reshape(n_u, n_x, n_v)

    # U|V: conditioning rows (v_j, x_k) -> [v, x, u]; permute to [u, x, v]
    # so both directions index [u, x, v] before averaging.
    features_uv = self._features(
      v_grid.repeat_interleave(n_x), x_unique.repeat(n_v, 1)
    )
    grid_uv = self.u_given_vx_.pdf_grid(u_grid, x=features_uv)
    grid_uv = grid_uv.reshape(n_v, n_x, n_u).permute(2, 1, 0)

    return 0.5 * (grid_vu + grid_uv)

  def log_pdf(
    self,
    uv: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Log of the optionally projected ``pdf``, floored at tiny.

    Parameters
    ----------
    uv : torch.Tensor, shape (n, 2)
        Pair pseudo-observations.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        Log-density values.
    """
    density = self.pdf(uv, x=x)
    return torch.log(torch.clamp(density, min=torch.finfo(density.dtype).tiny))

  def pdf_grid(
    self,
    u_grid: torch.Tensor,
    v_grid: torch.Tensor,
    *,
    x_row: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Density on the Cartesian product ``out[i, j] = c(u_grid[i], v_grid[j] | x)``.

    Available for every backend (each backend's ``pdf_grid`` predicts once
    per conditioning row).  ``x_row`` is a single covariate row reused on
    both axes; when ``None`` an empty covariate row is used.  Both
    Rosenblatt directions are evaluated on the same Cartesian product
    (transposing the reverse one) and averaged.

    The batch size and the Sinkhorn iteration count come from the controls,
    as they do for ``pdf``.
    """
    u_t, v_t, x_row_t = self._prepare_grid_inputs(u_grid, v_grid, x_row)

    with torch.inference_mode():
      density = self._unprojected_pdf_grids(u_t, v_t, x_row_t)[:, 0, :]

      if self.sinkhorn_iters is None:
        return density

      r, s = _sinkhorn_project(
        density,
        self._cell_weights(u_t),
        self._cell_weights(v_t),
        self.sinkhorn_iters,
      )
      return r[:, None] * density * s[None, :]

  # -------------------------------------------------------------------
  # h-functions (conditional CDFs along one axis)
  #
  # We follow pyvinecopulib's numbering convention: ``hfunc_i``
  # conditions on the i-th argument:
  #
  #   hfunc1(u, v | x) = P(V <= v | U = u, X = x) = F_{V | U, X}(v|u,x)
  #   hfunc2(u, v | x) = P(U <= u | V = v, X = x) = F_{U | V, X}(u|v,x)
  #
  # Equivalently, hfunc1 = dC/du and hfunc2 = dC/dv.
  # -------------------------------------------------------------------

  def fitted_hfunc1(self) -> torch.Tensor:
    """``h_1`` at each fitted row, out of fold.

    ``F_{V | U, X}(v_i | u_i, x_i)`` for the rows :meth:`fit` was given, each
    read off the V|U backend without ``v_i`` in its context -- the
    :meth:`~npcc.core.margin.ConditionalMargin.fitted_cdf` of that direction.
    These are the pseudo-observations a vine's next tree is fitted on where
    this pair's ``hfunc1`` feeds it; :meth:`hfunc1` at the same rows reads them
    off the model that has seen them.

    Returns
    -------
    torch.Tensor, shape (n,)
        One value per fitted row, kept ``eps`` inside ``(0, 1)``; ``nan``
        where the backend has none.
    """
    return self._kept_inside(self.v_given_ux_.fitted_cdf())

  def fitted_hfunc2(self) -> torch.Tensor:
    """``h_2`` at each fitted row, out of fold.

    The counterpart of :meth:`fitted_hfunc1`:
    ``F_{U | V, X}(u_i | v_i, x_i)``, read off the U|V backend without
    ``u_i`` in its context.

    Returns
    -------
    torch.Tensor, shape (n,)
        One value per fitted row, kept ``eps`` inside ``(0, 1)``; ``nan``
        where the backend has none.
    """
    return self._kept_inside(self.u_given_vx_.fitted_cdf())

  def fitted_logpdf(self) -> torch.Tensor:
    """The log density at each fitted row, out of fold.

    The two directions' :meth:`~npcc.core.margin.ConditionalMargin.fitted_logpdf`
    averaged as :meth:`pdf` averages their densities: each value read off
    backends that did not have that row's responses in their context, and
    for a chronological backend the one-step-ahead log density of the pair.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` where either direction has
        none.

    Raises
    ------
    ValueError
        If the pair projects its density with a Sinkhorn iteration, which
        needs the density on a grid rather than at the fitted rows.
    """
    if self.sinkhorn_iters is not None:
      raise ValueError(
        "RosenblattBicop.fitted_logpdf must be read with sinkhorn_iters=None; "
        f"got {self.sinkhorn_iters}. The projection rescales the density on "
        "a grid, which the fitted rows do not provide."
      )
    forward, reverse = self.fitted_logpdf_by_direction()
    return torch.logaddexp(forward, reverse) - math.log(2.0)

  def fitted_logpdf_by_direction(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Each direction's log density at each fitted row, out of fold.

    The two values :meth:`fitted_logpdf` averages, as
    :meth:`pdf_by_direction` gives the two :meth:`pdf` averages: each read
    off a backend that did not have that row's response in its context,
    and for a chronological backend each direction's one-step-ahead log
    density.

    Returns
    -------
    v_given_u : torch.Tensor, shape (n,)
        ``log f_{V | U, X}(v_i | u_i, x_i)``; ``nan`` where the backend has
        none.
    u_given_v : torch.Tensor, shape (n,)
        ``log f_{U | V, X}(u_i | v_i, x_i)``; ``nan`` where the backend has
        none.
    """
    return self.v_given_ux_.fitted_logpdf(), self.u_given_vx_.fitted_logpdf()

  def _kept_inside(self, values: torch.Tensor) -> torch.Tensor:
    """Clamp ``eps`` inside ``(0, 1)``, as every h-function value is."""
    return torch.clamp(values, self.eps, 1.0 - self.eps)

  def _hfunc1_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """``h_1(u, v | x) = P(V <= v | U = u, X = x) = F_{V | U, X}(v | u, x)``.

    Always available (the V|U regressor is always fitted). A direct read of
    the inner regressor's conditional CDF -- no integration, one batched inner
    ``cdf`` call. Convention matches
    :py:meth:`pyvinecopulib.Bicop.hfunc1`: ``hfunc1`` conditions on the first
    argument.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations, already prepared by ``_prep_args``.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        Conditional distribution values.
    """
    return self._h(self.v_given_ux_, u[:, 1], given=u[:, 0], x=x)

  def _hfunc2_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """``h_2(u, v | x) = P(U <= u | V = v, X = x) = F_{U | V, X}(u | v, x)``.

    A direct read of the U|V regressor's conditional CDF. Convention matches
    :py:meth:`pyvinecopulib.Bicop.hfunc2`: ``hfunc2`` conditions on the second
    argument.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations, already prepared by ``_prep_args``.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        Conditional distribution values.
    """
    return self._h(self.u_given_vx_, u[:, 0], given=u[:, 1], x=x)

  def _hinv1_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Invert ``_hfunc1_raw`` using the V|U backend's native quantiles.

    Overriding this optional leaf is what keeps the inversion exact and O(1)
    in backend calls: the inherited default bisects ``_hfunc1_raw``, which
    would turn one inner ``icdf`` into tens of batched forward passes and
    return an approximation of a quantile the backend already knows.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Column 0 is the conditioning value; column 1 is the level to invert.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        The inverted values.
    """
    return self._hinv(self.v_given_ux_, u[:, 1], given=u[:, 0], x=x)

  def _hinv2_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Invert ``_hfunc2_raw`` using the U|V backend's native quantiles.

    The counterpart of :meth:`_hinv1_raw`, and overridden for the same reason.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Column 0 is the level to invert; column 1 is the conditioning value.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        The inverted values.
    """
    return self._hinv(self.u_given_vx_, u[:, 0], given=u[:, 1], x=x)

  def _h(
    self,
    margin: ConditionalMargin,
    value: torch.Tensor,
    *,
    given: torch.Tensor,
    x: torch.Tensor | None,
  ) -> torch.Tensor:
    """One direction's conditional distribution, kept inside ``(0, 1)``."""
    features = self._features(given, self._covariates(x, value.shape[0]))
    return self._kept_inside(margin.cdf(value, x=features))

  def _hinv(
    self,
    margin: ConditionalMargin,
    level: torch.Tensor,
    *,
    given: torch.Tensor,
    x: torch.Tensor | None,
  ) -> torch.Tensor:
    """One direction's conditional quantile, checked and kept in ``(0, 1)``.

    The check is what catches a pair configured with a transform whose
    support is not the unit interval, which would otherwise hand the cascade
    a value no copula argument can take.
    """
    features = self._features(given, self._covariates(x, level.shape[0]))
    return self._checked_inverse(margin.icdf(level, x=features))

  def _checked_inverse(self, out: torch.Tensor) -> torch.Tensor:
    """Keep scalar and batched inversions on the same copula domain."""
    if not torch.isfinite(out).all():
      raise ValueError("Inverse h-function returned non-finite values.")
    if torch.any((out < 0) | (out > 1)):
      raise ValueError("Inverse h-function returned values outside [0, 1].")

    return torch.clamp(out, self.eps, 1.0 - self.eps)

  def sample(
    self,
    n: int,
    *,
    x: torch.Tensor | None = None,
    qrng: bool = False,
    seeds: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """Draw from the average of the two Rosenblatt directions.

    :meth:`pdf` is the equal-weight mixture of the two directions' densities,
    so each draw picks one of them with probability one half: a uniform first
    argument and the second by :meth:`hinv1` given it, or a uniform second
    argument and the first by :meth:`hinv2`. The draws then have
    :meth:`pdf`'s density.

    Overrides the inherited sampler, which always draws the first argument
    first and offers no hook for the choice; it has no raw leaf to leave
    behind.

    Parameters
    ----------
    n : int
        The number of draws.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per draw.
    qrng : bool, default=False
        Draw the base uniforms quasi-randomly, the one that picks the
        direction included.
    seeds : sequence of int, or None, optional
        Seeds of the draw, the first seeding a pseudo-random one; ``None``
        draws from fresh entropy.

    Returns
    -------
    torch.Tensor, shape (n, 2)
        The draws, on the estimator's device.

    Raises
    ------
    ValueError
        If the pair projects its density with a Sinkhorn iteration: the
        projection rescales the density on a grid, and neither direction's
        quantiles follow it.
    """
    if self.sinkhorn_iters is not None:
      raise ValueError(
        "RosenblattBicop.sample must be called with sinkhorn_iters=None; got "
        f"{self.sinkhorn_iters}. The projection rescales the density on a "
        "grid, and the draws would follow the density without it."
      )
    x_t = prepare_covariates(self, x, n)
    base = self._draw_uniform((n, 3), qrng=qrng, seeds=seeds or ())
    out = base[:, 1:].clone()
    first = base[:, 0] < 0.5
    # Each direction's inverse, and the argument it draws given the other.
    for rows, inverse, drawn in (
      (first, self.hinv1, 1),
      (~first, self.hinv2, 0),
    ):
      if not bool(rows.any()):
        continue
      # Inside `forecast_at`, each draw forecasts its own row; one direction
      # draws only some of them.
      with restricted_rows(rows):
        out[rows, drawn] = inverse(
          base[rows, 1:], x=None if x_t is None else x_t[rows]
        )
    return out

  # -------------------------------------------------------------------
  # Joint CDF
  # -------------------------------------------------------------------

  def _cdf_raw(
    self,
    u: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Joint CDF ``C(u_i, v_i | x_i)`` evaluated row-by-row.

    Trapezoidal integration of the inner conditional CDF, averaged over both
    Rosenblatt directions::

        C(u, v | x) = 0.5 (int_0^u F_{V|U,X}(v|s,x) ds
                           + int_0^v F_{U|V,X}(u|t,x) dt)

    The number of trapezoid steps is the controls'
    :attr:`~npcc.core.controls.FitControlsRosenblattBicop.cdf_n_int`;
    :meth:`cdf_grid` keeps its own, finer default, sharing one grid across the
    whole Cartesian product.

    Two inherited members reach this leaf *without* going through
    ``_prep_args`` -- ``rect_prob`` and ``cond_interval_prob`` call it
    directly, since their own arguments are rectangle corners rather than a
    pair argument. Neither is reachable here: both exist to serve a discrete
    edge, which this estimator refuses.

    Parameters
    ----------
    u : torch.Tensor, shape (n, 2)
        Pair pseudo-observations, already prepared by ``_prep_args``.
    x : torch.Tensor, shape (n, p), or None, optional
        Exogenous covariates, one row per observation.

    Returns
    -------
    torch.Tensor, shape (n,)
        Distribution values.
    """
    u_t, v_t = u[:, 0], u[:, 1]
    x_t = self._covariates(x, u.shape[0])

    cdf_v_dir = self._integrate_one_direction(
      upper=u_t, conditioned=v_t, x=x_t, module=self.v_given_ux_
    )
    cdf_u_dir = self._integrate_one_direction(
      upper=v_t, conditioned=u_t, x=x_t, module=self.u_given_vx_
    )
    return 0.5 * (cdf_v_dir + cdf_u_dir)

  def _integrate_one_direction(
    self,
    *,
    upper: torch.Tensor,
    conditioned: torch.Tensor,
    x: torch.Tensor,
    module: ConditionalMargin,
  ) -> torch.Tensor:
    """Compute int_eps^{upper_i} F(conditioned_i | s, x_i) ds for each row."""
    eps = self.eps
    n_int = self.cdf_n_int
    n = upper.shape[0]
    upper_safe = torch.clamp(upper, min=eps + 1e-12)

    # One integration grid per row, from eps up to that row's own upper
    # limit, so every row is integrated over its own interval.
    t = torch.linspace(
      0.0, 1.0, n_int + 1, dtype=torch.float64, device=self._device
    )
    s_grids = eps + (upper_safe.unsqueeze(1) - eps) * t.unsqueeze(0)

    s_flat = s_grids.reshape(-1)
    cond_flat = conditioned.repeat_interleave(n_int + 1)
    x_flat = x.repeat_interleave(n_int + 1, dim=0)

    features = self._features(s_flat, x_flat)
    cdf_flat = module.cdf(cond_flat, x=features)
    cdf_grid = cdf_flat.reshape(n, n_int + 1)

    # Per-row trapezoidal integral over the s axis.
    ds = torch.diff(s_grids, dim=1)
    avgs = 0.5 * (cdf_grid[:, :-1] + cdf_grid[:, 1:])
    return torch.sum(avgs * ds, dim=1)

  def cdf_grid(
    self,
    u_grid: torch.Tensor,
    v_grid: torch.Tensor,
    *,
    x_row: torch.Tensor | None = None,
    n_int: int = 64,
  ) -> torch.Tensor:
    """Cartesian-grid joint CDF ``out[i, j] = C(u_grid[i], v_grid[j] | x_row)``.

    Available for every backend (uses the inner ``cdf_grid`` fast path).
    Builds a single shared fine ``s``-grid covering ``[eps, max(u_grid)]``,
    evaluates the inner CDF on the Cartesian product ``(s_fine x v_grid)``
    (one forward pass per row of ``s_fine``), then for each ``u_grid[i]``
    reads off the cumulative trapezoidal integral up to ``u_grid[i]`` via
    interpolation, then averages the analogous ``v``-axis integral.
    """
    if n_int < 2:
      raise ValueError("n_int must be at least 2.")

    u_t, v_t, x_row_t = self._prepare_grid_inputs(u_grid, v_grid, x_row)

    cdf_v_dir = self._integrate_grid_one_direction(
      upper_grid=u_t,
      conditioned_grid=v_t,
      x_row=x_row_t,
      module=self.v_given_ux_,
      n_int=n_int,
    )
    cdf_u_dir = self._integrate_grid_one_direction(
      upper_grid=v_t,
      conditioned_grid=u_t,
      x_row=x_row_t,
      module=self.u_given_vx_,
      n_int=n_int,
    )
    return 0.5 * (cdf_v_dir + cdf_u_dir.T)

  def _integrate_grid_one_direction(
    self,
    *,
    upper_grid: torch.Tensor,
    conditioned_grid: torch.Tensor,
    x_row: torch.Tensor,
    module: ConditionalMargin,
    n_int: int,
  ) -> torch.Tensor:
    """Compute int_0^{upper_grid[i]} F(conditioned_grid[j] | s, x_row) ds.

    Returns shape ``(len(upper_grid), len(conditioned_grid))``.
    """
    eps = self.eps
    n_u, n_v = upper_grid.shape[0], conditioned_grid.shape[0]

    # Shared fine s-grid covering [eps, max(upper_grid)].
    s_max = torch.clamp(upper_grid.max(), min=eps + 1e-12)
    s_fine = torch.linspace(
      eps,
      float(s_max.item()),
      n_int + 1,
      dtype=torch.float64,
      device=self._device,
    )

    x_for_s = x_row.repeat_interleave(s_fine.shape[0], dim=0)
    features = self._features(s_fine, x_for_s)
    cdf_table = module.cdf_grid(conditioned_grid, x=features)

    # Cumulative trapezoid along axis=0.
    ds = torch.diff(s_fine)
    avgs = 0.5 * (cdf_table[:-1] + cdf_table[1:])
    cum = torch.zeros(
      (s_fine.shape[0], n_v), dtype=torch.float64, device=self._device
    )
    cum[1:] = torch.cumsum(avgs * ds.unsqueeze(1), dim=0)

    # For each upper_grid[i], interpolate cum at s = upper_grid[i].
    out = torch.empty((n_u, n_v), dtype=torch.float64, device=self._device)
    for j in range(n_v):
      out[:, j] = interp(upper_grid, s_fine, cum[:, j])
    return out

  # -------------------------------------------------------------------
  # Kendall's tau (sample-based, mirroring vinecopulib's KernelBicop, which
  # has no Python binding)
  # -------------------------------------------------------------------

  # Default seeds used by pyvinecopulib's
  # ``KernelBicop::parameters_to_tau``.  Reusing them gives bit-identical
  # reproducibility against vinecopulib.
  _GHALTON_DEFAULT_SEEDS: tuple[int, ...] = (
    204967043,
    733593603,
    184618802,
    399707801,
    290266245,
  )

  def tau(
    self,
    x_row: torch.Tensor | None = None,
    *,
    n: int = 1000,
    seeds: list[int] | None = None,
  ) -> float:
    """Kendall's tau via vinecopulib's ``KernelBicop::parameters_to_tau`` recipe.

    1. Draw a deterministic 2-D Generalised-Halton quasi-random sample
       ``(u_i, alpha_i)`` of size ``n`` via
       :func:`pyvinecopulib.utils.ghalton`.
    2. Apply the inverse Rosenblatt transform along the first axis:
       ``v_i = F_{V | U, X}^{-1}(alpha_i | u_i, x_row)``.  The resulting
       ``(u_i, v_i)`` pairs are distributed according to the fitted
       copula.
    3. Return the weighted (rank-)Kendall ``tau`` of the sample via
       :func:`pyvinecopulib.utils.wdm`.

    Available for every backend (uses the inner ``icdf``).
    """
    if n < 10:
      raise ValueError("n must be at least 10.")

    seeds_list = list(self._GHALTON_DEFAULT_SEEDS if seeds is None else seeds)
    quasi = self._prep(ghalton(n, 2, seeds_list))

    eps = self.eps
    u_t = torch.clamp(quasi[:, 0], eps, 1.0 - eps)
    alpha_t = torch.clamp(quasi[:, 1], eps, 1.0 - eps)

    if x_row is None:
      x_t = self._default_x(n)
    else:
      x_t = self._prepare_x_row(x_row).repeat_interleave(n, dim=0)

    # Inverse Rosenblatt: v = F_{V | U, X}^{-1}(alpha | u, x).
    v_t = self.v_given_ux_.icdf(alpha_t, x=self._features(u_t, x_t))

    return float(wdm(to_numpy(u_t), to_numpy(v_t), "tau"))
