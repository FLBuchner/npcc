"""Original-scale distributions: conditional margins and a conditional copula.

Sklar's theorem in its conditional form writes ``F_{Y | Z}`` as a copula of the
conditional margins. :class:`RosenblattDist` is that factorization as an
object: one :class:`~npcc.core.margin.ConditionalMargin` per variable and either
decomposition of the copula -- :class:`~npcc.core.chaincop.RosenblattChaincop`,
:class:`~npcc.core.vinecop.RosenblattVinecop`, or a
:class:`~npcc.core.mixture.RosenblattMixture` of either. Covariates ``x`` are
``Z``: absent in the unconditional setting, the regressors in the i.i.d. one.

**Two-step fit, out of fold.** :meth:`RosenblattDist.fit` fits the margins and
then the copula on the margins' probability integral transforms of the fitted
rows. Each transform is the margin's
:meth:`~npcc.core.margin.ConditionalMargin.fitted_cdf`, computed without that
row's response in the backend's context: a backend that has seen a response
places it better than a new one, so in-sample transforms are under-dispersed,
crowded toward ``0.5``, and a copula fitted on them would be fitted on data
less spread than any it is evaluated on.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Self, cast

import torch
from pyvinecopulib.core import ControlsLike, MarginLike, VinedistBase
from pyvinecopulib.core.extend import prepare_covariates
from pyvinecopulib.margins import as_margin, resolve_margin_controls

from npcc.core._placement import TensorPlacement, resolve_device
from npcc.core._trim import spread_gaps

#: Clamp of the fitted transforms, the bounds pyvinecopulib's ``trim`` keeps
#: every copula argument inside in ``float64``.
_TRIM: float = 1e-10


def _unshare(margins: Sequence[MarginLike[torch.Tensor]]) -> list[Any]:
  """Give every position its own margin, copying only what is aliased.

  Fitting a margin mutates it, so one margin standing at several positions
  would end up on the fit from the last column.
  """
  seen: set[int] = set()
  out: list[Any] = []
  for margin in margins:
    if id(margin) in seen:
      out.append(copy.deepcopy(margin))
    else:
      seen.add(id(margin))
      out.append(margin)
  return out


class RosenblattDist(TensorPlacement, VinedistBase[torch.Tensor]):
  """Original-scale distribution: conditional margins and a Rosenblatt copula.

  The copula is either decomposition, a chain rule or a vine, or an
  equal-weight mixture of either; the evaluation surface is the same --
  :meth:`logpdf`, :meth:`pdf`, :meth:`loglik`, :meth:`sample`,
  :meth:`copula_layout` and the marginal transforms -- with the Rosenblatt
  transforms wherever the copula has them, which a mixture does not.

  The density is the margins' times the copula's own ``pdf``, and
  :meth:`sample` maps the copula's own ``sample`` through the margins'
  quantile functions, so the two describe one distribution whenever the
  copula's do. For a vine they are those of the mixture over its drawing
  orders, and :meth:`rosenblatt`, :meth:`inverse_rosenblatt` and
  :meth:`sample_conditional` work along the structure's one order (see
  :class:`~npcc.core.vinecop.RosenblattVinecop`).

  The fit controls name the placement, and the observations are brought onto
  it -- so a NumPy array or a CPU tensor handed to a CUDA-configured
  distribution is converted rather than refused.

  Parameters
  ----------
  copula : RosenblattChaincop, RosenblattVinecop, or RosenblattMixture
      The copula, fitted or not. Any ``VinecopLike`` is hosted for
      evaluation, but only these are fitted by :meth:`fit`.
  margins : sequence of MarginLike, or MarginLike
      One margin per variable, normally a
      :class:`~npcc.core.margin.ConditionalMargin`; a single unfitted one is
      copied per variable.

  Notes
  -----
  This class intentionally does not declare ``vinecop_class`` or
  ``margin_class``. The generic :meth:`VinedistBase.from_data` construction
  path cannot construct either decomposition correctly. Construct the
  required parts first and then call :meth:`fit`.
  """

  supports_fit_covariates: bool = True

  def __init__(
    self,
    # A `VinecopLike` by the base's reading, but neither a chain nor a mixture
    # is one -- they have no `structure` -- so the type is the base's
    # `_bind_dist` own, which reads the dimension off `dim` first.
    copula: Any,  # noqa: ANN401 - see the comment above
    # Upstream's own type, and not narrowed to a sequence: a single margin
    # standing for every variable is a documented call, and a foreign
    # distribution object is coerced with `as_margin` rather than refused.
    margins: object,
  ) -> None:
    super().__init__(copula, margins)
    # The copula names the placement, since it was constructed with it and
    # holds the estimators that evaluate on it. Recording it here is what
    # lets the inherited data-scale surface place a foreign array: the base's
    # `_prep` infers a placement from arrays this object holds, and a
    # distribution holds only its two parts.
    self._set_placement(getattr(copula, "_device", None))

  @property
  def copula(self) -> Any:  # noqa: ANN401 - the copula as it was given
    """The copula: a chain, a vine, or a mixture of either."""
    return self._vinecop

  @classmethod
  def _coerce_fit_data(
    cls,
    # Anything `torch.as_tensor` accepts, which is this hook's whole job: a
    # caller may reasonably hand a NumPy array to a torch distribution.
    y: object,
    controls: ControlsLike | None,
  ) -> torch.Tensor:
    """Put the fit inputs on the placement the controls name.

    The **controls** decide the placement and the data follow, not the other
    way round. Every other part of the lane is built from the controls -- the
    conditional margins through
    :func:`~npcc.core.registry.create_backend`, the copula's estimators
    through the same controls -- so reading the placement off ``y`` instead
    would leave the margins wherever the caller's data happened to be while
    the copula went to the controls' device, and the first concatenation of
    the two would fail.

    ``float64`` throughout, which is this package's working precision: an
    integer ``y`` would otherwise give the margins an integer grid.

    Parameters
    ----------
    y : object
        The caller's observations, in any form ``torch.as_tensor`` accepts.
    controls : ControlsLike, or None
        Fit configuration. Its ``device``, when it has one, is the placement.
        Observation weights ride here too, and are refused against each part's
        ``supports_weights`` one level up rather than placed here.

    Returns
    -------
    torch.Tensor
        The observations, on the placement the controls name.
    """
    del cls

    device = resolve_device(getattr(controls, "device", None))
    return torch.as_tensor(y).to(device=device, dtype=torch.float64)

  @classmethod
  def fitted_copula_data(
    cls,
    margins: Sequence[MarginLike[torch.Tensor]],
    y: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """The copula-scale data of the fitted rows, out of fold.

    The fit-time counterpart of :meth:`copula_data`: column ``j`` is margin
    ``j``'s :meth:`~npcc.core.margin.ConditionalMargin.fitted_cdf`, each
    fitted row's transform computed without its own response in the
    backend's context. A margin with no such method -- one from another
    library -- contributes its in-sample ``cdf`` at ``y`` instead. The
    values are clamped inside ``(0, 1)`` as :meth:`copula_data` clamps them.

    A row where any margin has no value -- a gap or warm-up row of a
    chronological series -- is missing in every column, so that the copula's
    regressions all see one series of gap rows.

    Parameters
    ----------
    margins : sequence of MarginLike
        One fitted margin per variable, in variable order, fitted on ``y``
        and ``x``.
    y : torch.Tensor, shape (n, d)
        The observations the margins were fitted on. That they are is the
        caller's promise: a margin's fitted transforms are checked against
        ``y``'s row count only, and ``y`` itself is read only by a margin
        without ``fitted_cdf``.
    x : torch.Tensor, shape (n, p), or None, optional
        The covariates they were fitted on, read only by a margin without
        ``fitted_cdf``.

    Returns
    -------
    torch.Tensor, shape (n, d)
        The copula-scale data the copula is fitted on.

    Raises
    ------
    ValueError
        If ``y`` does not carry one column per margin, a margin has atoms, or
        a margin's fitted transforms are not one per row of ``y``.
    """
    resolved = [as_margin(m) for m in margins]
    if y.ndim != 2 or y.shape[1] != len(resolved):
      raise ValueError(
        f"y must have shape (n, {len(resolved)}); got {tuple(y.shape)}"
      )
    if "d" in cls.copula_var_types(resolved):
      raise ValueError(
        f"{cls.__name__} must have continuous margins; got var_types="
        f"{cls.copula_var_types(resolved)}. Its copulas model no atoms."
      )
    x = prepare_covariates(y, x, int(y.shape[0]))
    columns: list[torch.Tensor] = []
    for j, margin in enumerate(resolved):
      fitted = getattr(margin, "fitted_cdf", None)
      if fitted is not None:
        column = torch.as_tensor(fitted())
      elif x is not None and getattr(margin, "supports_covariates", False):
        # `MarginLike.cdf` declares no `x`; the flag is what says it reads one.
        reads_x: Any = margin
        column = torch.as_tensor(reads_x.cdf(y[:, j], x=x))
      else:
        column = torch.as_tensor(margin.cdf(y[:, j]))
      if column.shape != (y.shape[0],):
        raise ValueError(
          f"margin {j} must have been fitted on the {y.shape[0]} rows of y; "
          f"its fitted transforms have shape {tuple(column.shape)}"
        )
      columns.append(column.to(device=y.device, dtype=y.dtype))
    u = torch.clamp(torch.stack(columns, dim=1), _TRIM, 1.0 - _TRIM)
    return spread_gaps(u)

  def fit(
    self,
    y: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    margin_controls: object = None,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Re-estimate both halves of this distribution, in place.

    The two-step estimator over the parts this object holds: each margin is
    re-estimated from its own column, and the copula on the margins'
    out-of-fold transforms of the same rows (:meth:`fitted_copula_data`). A
    vine re-estimates its pairs along the structure it has, a chain along its
    order, and a mixture its members, drawing them on its first fit.

    Parameters
    ----------
    y : array, shape (n, d), dtype float
        Observations on the original scale.
    controls : ControlsLike, or None, optional
        Copula fit configuration, handed to every pair copula or chain factor.
    margin_controls : object, or None, optional
        Marginal fit configuration, per variable as in
        :func:`pyvinecopulib.margins.resolve_margin_controls`. A
        :class:`~npcc.core.margin.ConditionalMargin` is configured at
        construction and refuses any.
    x : array, shape (n, p), or None, optional
        Exogenous covariates, reaching each margin that declares
        ``supports_covariates`` and the copula.

    Returns
    -------
    RosenblattDist
        ``self``, so the call chains.

    Raises
    ------
    ValueError
        If ``y`` is not two-dimensional, or its width does not match this
        distribution's dimension.
    TypeError
        If a controls object carries weights the part it configures cannot
        honor.
    NotImplementedError
        If the held copula has no ``fit``.
    """
    cls = type(self)
    data = cls._coerce_fit_data(y, controls)
    if data.ndim != 2:
      raise ValueError(f"y must be two-dimensional; got {data.ndim} dimensions")
    n, d = int(data.shape[0]), int(data.shape[1])
    if d != self.dim:
      raise ValueError(
        f"y has {d} columns but this {cls.__name__} has {self.dim} "
        f"variables; construct a {cls.__name__} of that dimension instead."
      )
    x_t = prepare_covariates(data, x, n)
    self._check_covariates(x_t, n)

    labels = [getattr(m, "name", None) for m in self._margins]
    named = None if any(label is None for label in labels) else labels
    per_variable = resolve_margin_controls(
      margin_controls, d, names=cast("Sequence[str] | None", named)
    )
    margins = [
      cls._fit_margin(margin, data[:, j], per_variable[j], verb="fit", x=x_t)
      for j, margin in enumerate(_unshare(self._margins))
    ]
    u = cls.fitted_copula_data(margins, data, x=x_t)
    copula = self._reestimate_copula(
      u,
      var_types=cls.copula_var_types(margins),
      controls=controls,
      x=x_t,
      verb="fit",
    )
    self._bind_dist(copula, margins)
    return self

  def select(
    self,
    y: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    margin_controls: object = None,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Refuse: neither half of this distribution re-selects.

    The inherited method re-estimates the margins in place and only then asks
    the copula to re-select, which a Rosenblatt copula refuses, so it would
    fail with the margins already changed. Choose a structure with
    :func:`~npcc.core.vinecop.select_structure` and :meth:`fit` instead.

    Parameters
    ----------
    y : torch.Tensor, shape (n, d)
        Observations on the original scale; unused.
    controls : ControlsLike, or None, optional
        Unused.
    margin_controls : object, or None, optional
        Unused.
    x : torch.Tensor, shape (n, p), or None, optional
        Unused.

    Returns
    -------
    RosenblattDist
        Never returns.

    Raises
    ------
    NotImplementedError
        Always.
    """
    del y, controls, margin_controls, x
    raise NotImplementedError(
      f"{type(self).__name__}.select must not be called: a Rosenblatt copula "
      "does not re-select. Construct the copula on a structure from "
      "select_structure and call fit instead."
    )

  def marginal_cdf(
    self, y: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Apply each margin's ``cdf`` to its column.

    Upstream answers on the array namespace the margins answer in; this
    distribution answers in ``float64`` torch on its own device whatever its
    margins are, so a pyvinecopulib margin that answers in NumPy, such as
    ``Kde1d``, changes no return type.

    Parameters
    ----------
    y : torch.Tensor, shape (n, d)
        Observations on the original scale.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, forwarded to every margin that reads them.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Marginal distribution values.
    """
    return self._prep(super().marginal_cdf(y, x=x))

  def marginal_icdf(
    self, u: torch.Tensor, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Apply each margin's ``icdf`` to its column.

    What :meth:`sample`, ``sample_conditional`` and ``inverse_rosenblatt``
    return, so it answers in ``float64`` torch on this distribution's device
    whatever its margins are; see :meth:`marginal_cdf`.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale values.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, forwarded to every margin that reads them.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Observations on the original scale.
    """
    return self._prep(super().marginal_icdf(u, x=x))

  def fitted_logpdf(self) -> torch.Tensor:
    """The joint log density at each fitted row, out of fold.

    The margins' :meth:`~npcc.core.margin.ConditionalMargin.fitted_logpdf`
    plus the copula's ``fitted_logpdf`` at the same rows: every piece is read
    off a backend that did not have the row's own responses in its context.
    With chronological backends it is the prequential log score of the
    series, each factor or edge read from its forecast issued at the row
    before, so one fit scores every row of a test period; with tabular ones,
    the cross-fitted log score of the fitted rows.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row, on the original scale; ``nan`` at a
        gap or warm-up row.

    Raises
    ------
    TypeError
        If a margin or the copula has no ``fitted_logpdf``.
    """
    parts = [*self._margins, self._vinecop]
    readers = [getattr(part, "fitted_logpdf", None) for part in parts]
    missing = [
      type(part).__name__
      for part, reader in zip(parts, readers, strict=True)
      if reader is None
    ]
    if missing:
      raise TypeError(
        f"{type(self).__name__}.fitted_logpdf needs a fitted_logpdf on every "
        f"margin and on the copula; {', '.join(missing)} has none. Fit "
        "ConditionalMargin margins and a Rosenblatt copula."
      )
    logs = [torch.as_tensor(reader()) for reader in readers if reader]
    return torch.stack([v.to(logs[0]) for v in logs]).sum(dim=0)
