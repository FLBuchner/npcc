"""Constant copulas: references whose dependence ignores the covariates.

Every study scores its conditional copulas against copulas that are fitted
once, on the training pseudo-observations the other arms are fitted on, and
that do not move with the covariates. They answer whether the copula has to
be conditional at all.

- **The constant vine** (:data:`VINE`), a main reference: an
  equal-weight mixture of simplified vines, one per structure of the
  cell's vine arm, in the vine arm's order. Each pair copula's family is
  selected among pyvinecopulib's default families, parametric and TLL, by
  a criterion the caller names (``"bic"`` or ``"aic"``, pyvinecopulib's
  ``selection_criterion``; there is no default), and none reads a
  covariate. Every other control is pyvinecopulib's default. Each member
  is a density, so the mixture is one and is never corrected for mass.
- **The Gaussian copula** (:data:`GAUSSIAN`), a main reference: the
  correlation matrix of the normal scores ``Phi^{-1}(u)`` of the same rows,
  with no average.
- **The TLL vine** (:data:`TLL_VINE`), a supplement reference: pyvinecopulib's
  TLL pair copulas on the vine arm's first structure, Dissmann's, as the
  S2 study fits its TLL vine.

Every argument the copulas are fitted on or evaluated at is clipped into
``[eps, 1 - eps]``, ``eps`` :data:`EPS`, the clamp the chain and the vine
apply to theirs (:class:`~npcc.core.FitControlsRosenblattBicop`'s ``eps``),
so that no arm pays at a PIT near 0 or 1 what another does not. The
uniforms a draw is made from are used as given. A density of zero, or one that is not finite, is returned as it is,
``-inf`` or ``nan`` on the log scale: the callers report it and never floor
it. :func:`fit_constant` fits them, and :class:`ConstantCopulas` evaluates
their log densities and draws from the vine and the Gaussian copula by
inverse Rosenblatt transforms of uniforms the caller gives, so that they
share another arm's random numbers. :class:`ConstantSampler` and
:func:`constant_samplers` give those draws as maps from rows of uniforms,
under the arm names :data:`SAMPLER_NAMES`.

``scripts/paper/const_copula_screen/`` holds the screen behind the mixture
and the check that its mass is one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyvinecopulib as pv
from scipy import special

from npcc.core import FitControlsRosenblattBicop

if TYPE_CHECKING:
  from collections.abc import Sequence

__all__ = [
  "ARMS",
  "CRITERIA",
  "EPS",
  "GAUSSIAN",
  "SAMPLED",
  "SAMPLER_NAMES",
  "SELECTION_CRITERION",
  "TLL_VINE",
  "VINE",
  "ConstantCopulas",
  "ConstantSampler",
  "GaussianCopula",
  "complete_rows",
  "constant_samplers",
  "fit_constant",
  "fit_mixture",
  "fit_tll_vine",
  "log_mean_exp",
  "structure_from_json",
  "structure_json",
]

#: The constant vine's label: the equal-weight mixture of its members.
VINE = "vine"
#: The Gaussian copula's label.
GAUSSIAN = "gaussian"
#: The TLL vine's label.
TLL_VINE = "tll-vine"
#: Every constant copula, the vine mixture first.
ARMS: tuple[str, ...] = (VINE, GAUSSIAN, TLL_VINE)
#: The constant copulas drawn from; the TLL vine has its density alone.
SAMPLED: tuple[str, ...] = (VINE, GAUSSIAN)
#: The criteria a mixture member's pair copulas may be selected by.
CRITERIA: tuple[str, ...] = ("bic", "aic")
#: The criterion every study's constant vine is fitted with, fixed by the
#: rule of the experiment plan (npcc-paper PR #8 at 6eeb750, "Constant
#: copulas"): BIC only if its divergence is below AIC's by more than two SE
#: on the screen's 30 truths, AIC otherwise. The rerun gave BIC - AIC =
#: +0.0043 (SE 0.0027): AIC. ``scripts/paper/const_copula_screen/rule.py``
#: computes it, and ``summaries/const_copula_screen_2026-12-25/rule.txt``
#: records it. Written out here so that no change of pyvinecopulib's default
#: can change it.
SELECTION_CRITERION = "aic"
#: How far inside the unit interval every argument is kept: the clamp of
#: the chain's and the vine's pair copulas, their controls' default.
EPS: float = FitControlsRosenblattBicop.eps
#: The sampled copulas' arm names, as every study's tables name them.
SAMPLER_NAMES: dict[str, str] = {
  VINE: "constant-vine",
  GAUSSIAN: "constant-gaussian",
}


def complete_rows(u: np.ndarray) -> np.ndarray:
  """The rows of ``u`` with every value finite.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      Pseudo-observations, NaN where missing, such as a series' warm-up.

  Returns
  -------
  numpy.ndarray, shape (m, d)
      The complete rows, as float64.

  Raises
  ------
  ValueError
      If ``u`` is not two-dimensional, or a complete row leaves ``[0, 1]``.
  """
  u = np.asarray(u, dtype=np.float64)
  if u.ndim != 2:
    raise ValueError(f"u must be an (n, d) array; got shape {u.shape}")
  kept = u[np.isfinite(u).all(axis=1)]
  if ((kept < 0.0) | (kept > 1.0)).any():
    raise ValueError(
      "u must hold pseudo-observations in [0, 1]; got values outside it"
    )
  return kept


def _clipped(u: np.ndarray, eps: float) -> np.ndarray:
  """``u`` clipped into ``[eps, 1 - eps]``, in the layout pv reads."""
  return np.asfortranarray(np.clip(np.asarray(u, np.float64), eps, 1.0 - eps))


def structure_json(structure: pv.RVineStructure | pv.Vinecop) -> str:
  """A structure's R-vine matrix as JSON, as a cell's ``members`` stores it.

  Parameters
  ----------
  structure : pyvinecopulib.RVineStructure or pyvinecopulib.Vinecop
      The structure, or a vine holding it.

  Returns
  -------
  str
      The matrix as a JSON list of rows.
  """
  return json.dumps(np.asarray(structure.matrix).tolist())


def structure_from_json(text: str) -> pv.RVineStructure:
  """The structure of an R-vine matrix stored as JSON.

  Parameters
  ----------
  text : str
      A JSON list of rows, as :func:`structure_json` writes it.

  Returns
  -------
  pyvinecopulib.RVineStructure
      The structure.
  """
  matrix = np.asarray(json.loads(text), dtype=np.uint64)
  return pv.RVineStructure.from_matrix(matrix)


def log_mean_exp(member_logs: np.ndarray) -> np.ndarray:
  """The log density of the members' equal-weight mixture.

  Parameters
  ----------
  member_logs : numpy.ndarray, shape (k, n)
      Each member's log density at the same points.

  Returns
  -------
  numpy.ndarray, shape (n,)
      ``log((1 / k) sum_j exp(member_logs[j]))``, without leaving log
      space.
  """
  logs = np.asarray(member_logs, dtype=np.float64)
  return special.logsumexp(logs, axis=0) - np.log(logs.shape[0])


def fit_mixture(
  u: np.ndarray,
  structures: Sequence[pv.RVineStructure],
  *,
  criterion: str,
  eps: float = EPS,
) -> list[pv.Vinecop]:
  """One simplified vine per structure, families selected by ``criterion``.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The training pseudo-observations; incomplete rows are dropped.
  structures : sequence of pyvinecopulib.RVineStructure
      The structures, in the mixture's order.
  criterion : str
      pyvinecopulib's ``selection_criterion`` among its default families,
      one of :data:`CRITERIA`.
  eps : float, default=1e-6
      The clip of every argument.

  Returns
  -------
  list of pyvinecopulib.Vinecop
      The fitted members, in the order of ``structures``.

  Raises
  ------
  ValueError
      If the criterion is unknown, no structure is given, or one is not on
      ``d`` variables.
  """
  if criterion not in CRITERIA:
    raise ValueError(f"criterion must be one of {CRITERIA}; got {criterion!r}")
  data = _clipped(complete_rows(u), eps)
  if not structures:
    raise ValueError("structures must hold at least one; got none")
  d = data.shape[1]
  dims = [int(s.dim) for s in structures]
  if any(dim != d for dim in dims):
    raise ValueError(
      f"structures must be on the d = {d} variables of u; got dimensions {dims}"
    )
  controls = pv.FitControlsVinecop(selection_criterion=criterion)
  return [
    pv.Vinecop.from_data(data, structure=s, controls=controls)
    for s in structures
  ]


def fit_tll_vine(
  u: np.ndarray, structure: pv.RVineStructure, *, eps: float = EPS
) -> pv.Vinecop:
  """The TLL vine: pyvinecopulib's TLL pair copulas on one structure.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The training pseudo-observations; incomplete rows are dropped.
  structure : pyvinecopulib.RVineStructure
      The structure, the vine arm's first.
  eps : float, default=1e-6
      The clip of every argument.

  Returns
  -------
  pyvinecopulib.Vinecop
      The fitted vine.
  """
  data = _clipped(complete_rows(u), eps)
  controls = pv.FitControlsVinecop(family_set=[pv.BicopFamily.tll])
  return pv.Vinecop.from_data(data, structure=structure, controls=controls)


@dataclass(frozen=True)
class GaussianCopula:
  """A Gaussian copula with a given correlation matrix.

  Attributes
  ----------
  correlation : numpy.ndarray, shape (d, d)
      The correlation matrix, positive definite.
  eps : float, default=1e-6
      The clip of every argument.
  """

  correlation: np.ndarray
  eps: float = EPS

  @classmethod
  def from_data(cls, u: np.ndarray, *, eps: float = EPS) -> GaussianCopula:
    """The correlations of the normal scores of ``u``'s complete rows.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        The training pseudo-observations.
    eps : float, default=1e-6
        The clip of every argument.

    Returns
    -------
    GaussianCopula
        The fitted copula.

    Raises
    ------
    ValueError
        If the correlation matrix is not positive definite.
    """
    scores = special.ndtri(_clipped(complete_rows(u), eps))
    correlation = np.atleast_2d(np.corrcoef(scores, rowvar=False))
    copula = cls(correlation, eps)
    copula.cholesky()
    return copula

  def cholesky(self) -> np.ndarray:
    """The lower Cholesky factor of the correlation matrix.

    Returns
    -------
    numpy.ndarray, shape (d, d)
        ``L`` with ``L @ L.T`` the correlation matrix.

    Raises
    ------
    ValueError
        If the correlation matrix is not positive definite.
    """
    try:
      return np.linalg.cholesky(self.correlation)
    except np.linalg.LinAlgError as exc:
      raise ValueError(
        f"the Gaussian copula's correlation must be positive definite; got "
        f"{self.correlation.tolist()}"
      ) from exc

  def logpdf(self, u: np.ndarray) -> np.ndarray:
    """The copula log density at each row of ``u``.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    numpy.ndarray, shape (n,)
        ``log c(u)``.
    """
    x = special.ndtri(_clipped(u, self.eps))
    lower = self.cholesky()
    z = np.linalg.solve(lower, x.T).T
    log_det = np.log(np.diag(lower)).sum()
    return -log_det - 0.5 * ((z**2).sum(axis=1) - (x**2).sum(axis=1))

  def inverse_rosenblatt(self, w: np.ndarray) -> np.ndarray:
    """Draws from the copula, one per row of independent uniforms ``w``.

    The transform in the variables' order, ``Phi(L Phi^{-1}(w))`` with
    ``L`` the lower Cholesky factor, so that variable ``j`` reads the
    first ``j + 1`` uniforms. The uniforms are used as given, not clipped.

    Parameters
    ----------
    w : numpy.ndarray, shape (n, d)
        Independent uniforms in ``(0, 1)``.

    Returns
    -------
    numpy.ndarray, shape (n, d)
        The draws.
    """
    z = special.ndtri(np.asarray(w, dtype=np.float64))
    return special.ndtr(z @ self.cholesky().T)


@dataclass(frozen=True)
class ConstantCopulas:
  """The constant copulas of one cell, fitted.

  Attributes
  ----------
  members : tuple of pyvinecopulib.Vinecop
      The constant vine mixture's members, in the vine arm's order; empty
      where the mixture was not fitted.
  criterion : str or None
      The criterion the members' families were selected by; ``None``
      without members.
  gaussian : GaussianCopula
      The Gaussian copula.
  tll_vine : pyvinecopulib.Vinecop
      The TLL vine on the first structure.
  eps : float, default=1e-6
      The clip of every argument.
  """

  members: tuple[pv.Vinecop, ...]
  criterion: str | None
  gaussian: GaussianCopula
  tll_vine: pv.Vinecop
  eps: float = EPS

  @property
  def arms(self) -> tuple[str, ...]:
    """The labels of the copulas fitted, in the order of :data:`ARMS`.

    Returns
    -------
    tuple of str
        :data:`ARMS`, without the mixture where it has no members.
    """
    return tuple(a for a in ARMS if a != VINE or self.members)

  def member_logpdf(self, u: np.ndarray) -> np.ndarray:
    """Each mixture member's log density at each row of ``u``.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    numpy.ndarray, shape (k, n)
        One row per member.

    Raises
    ------
    ValueError
        If the mixture was not fitted.
    """
    if not self.members:
      raise ValueError("member_logpdf needs the mixture fitted; got none")
    at = _clipped(u, self.eps)
    return np.stack([np.asarray(m.logpdf(at)) for m in self.members])

  def logpdf(self, u: np.ndarray) -> dict[str, np.ndarray]:
    """Every fitted constant copula's log density at each row of ``u``.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    dict of str to numpy.ndarray, shape (n,)
        By label of :attr:`arms`; the mixture's is the log-mean-exp of its
        members' (:func:`log_mean_exp`).
    """
    at = _clipped(u, self.eps)
    out = {
      GAUSSIAN: self.gaussian.logpdf(at),
      TLL_VINE: np.asarray(self.tll_vine.logpdf(at)),
    }
    if self.members:
      out[VINE] = log_mean_exp(self.member_logpdf(at))
    return {arm: out[arm] for arm in self.arms}

  def sample(
    self, arm: str, members: np.ndarray, levels: np.ndarray
  ) -> np.ndarray:
    """Draws by inverse Rosenblatt transforms of given uniforms.

    Parameters
    ----------
    arm : str
        One of :data:`SAMPLED`.
    members : numpy.ndarray of int, shape (n,)
        Each draw's mixture member, in ``0, ..., k - 1``; read by the
        mixture alone.
    levels : numpy.ndarray, shape (n, d)
        Each draw's independent uniforms in ``(0, 1)``, used as given.

    Returns
    -------
    numpy.ndarray, shape (n, d)
        The draws in the unit cube: the mixture's draw ``i`` is member
        ``members[i]``'s inverse Rosenblatt transform of ``levels[i]``.

    Raises
    ------
    ValueError
        If ``arm`` is not sampled or not fitted, or a member index is out
        of range.
    """
    levels = np.asarray(levels, dtype=np.float64)
    if arm == GAUSSIAN:
      return self.gaussian.inverse_rosenblatt(levels)
    if arm != VINE or not self.members:
      raise ValueError(
        f"arm must be one of the fitted {[a for a in self.arms if a in SAMPLED]}"
        f"; got {arm!r}"
      )
    members = np.asarray(members)
    k = len(self.members)
    if members.shape != levels.shape[:1] or (
      len(members) and (members.min() < 0 or members.max() >= k)
    ):
      raise ValueError(
        f"members must give one index in [0, {k}) per row of levels; got "
        f"shape {members.shape} for {levels.shape[0]} rows"
      )
    out = np.empty_like(levels)
    at = np.asfortranarray(levels)
    for j, member in enumerate(self.members):
      pick = np.flatnonzero(members == j)
      if len(pick):
        out[pick] = np.asarray(member.inverse_rosenblatt(at[pick]))
    return out


def fit_constant(
  u: np.ndarray,
  structures: Sequence[pv.RVineStructure],
  *,
  criterion: str | None,
  eps: float = EPS,
) -> ConstantCopulas:
  """Fit the constant copulas on one cell's training rows.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The training pseudo-observations the cell's other arms are fitted
      on; incomplete rows are dropped.
  structures : sequence of pyvinecopulib.RVineStructure
      The vine arm's structures, in its order, Dissmann's first.
  criterion : str or None
      The mixture's family selection criterion, one of :data:`CRITERIA`;
      ``None`` fits no mixture, only the Gaussian copula and the TLL vine.
  eps : float, default=1e-6
      The clip of every argument.

  Returns
  -------
  ConstantCopulas
      The fitted copulas.

  Raises
  ------
  ValueError
      If no structure is given.
  """
  if not structures:
    raise ValueError("structures must hold at least one; got none")
  members = (
    ()
    if criterion is None
    else tuple(fit_mixture(u, structures, criterion=criterion, eps=eps))
  )
  return ConstantCopulas(
    members=members,
    criterion=criterion,
    gaussian=GaussianCopula.from_data(u, eps=eps),
    tll_vine=fit_tll_vine(u, structures[0], eps=eps),
    eps=eps,
  )


@dataclass(frozen=True)
class ConstantSampler:
  """One sampled constant copula as a map from rows of uniforms to draws.

  Row ``i`` of the uniforms holds the ``d`` levels of the inverse
  Rosenblatt transform and, for the vine, a last column that picks the
  member: choice ``v`` picks member ``floor(k v)``, as A1's
  :func:`~npcc.experiments.application.forecast.member_index` picks the
  vine mixture's.

  Attributes
  ----------
  copulas : ConstantCopulas
      The fitted constant copulas.
  arm : str
      One of :data:`SAMPLED`.
  """

  copulas: ConstantCopulas
  arm: str

  @property
  def d(self) -> int:
    """The number of variables.

    Returns
    -------
    int
        ``d``.
    """
    return int(self.copulas.gaussian.correlation.shape[0])

  @property
  def n_uniforms(self) -> int:
    """The uniforms one draw reads.

    Returns
    -------
    int
        ``d + 1`` for the vine, ``d`` for the Gaussian copula.
    """
    return self.d + int(self.arm == VINE)

  def simulate(self, n: int, uniforms: np.ndarray) -> np.ndarray:
    """Map ``n`` rows of independent uniforms to ``n`` draws.

    Parameters
    ----------
    n : int
        The number of draws.
    uniforms : numpy.ndarray, shape (n, n_uniforms)
        Independent uniforms in ``(0, 1)``, used as given.

    Returns
    -------
    numpy.ndarray, shape (n, d)
        Draws on the copula scale.

    Raises
    ------
    ValueError
        If the uniforms are not ``(n, n_uniforms)``.
    """
    w = np.asarray(uniforms, dtype=np.float64)
    if w.shape != (n, self.n_uniforms):
      raise ValueError(
        f"uniforms must have shape ({n}, {self.n_uniforms}); got {w.shape}"
      )
    if self.arm != VINE:
      return self.copulas.sample(self.arm, np.zeros(n, dtype=np.int64), w)
    k = len(self.copulas.members)
    members = np.minimum((w[:, self.d] * k).astype(np.int64), k - 1)
    return self.copulas.sample(self.arm, members, w[:, : self.d])


def constant_samplers(
  u: np.ndarray,
  structures: Sequence[pv.RVineStructure],
  *,
  criterion: str = SELECTION_CRITERION,
) -> dict[str, ConstantSampler]:
  """The sampled constant copulas of one cell, by arm name.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The cell's training pseudo-observations.
  structures : sequence of pyvinecopulib.RVineStructure
      The vine arm's structures, in its order.
  criterion : str, default=SELECTION_CRITERION
      The vine's selection criterion.

  Returns
  -------
  dict of str to ConstantSampler
      ``"constant-vine"`` and ``"constant-gaussian"``
      (:data:`SAMPLER_NAMES`).
  """
  fitted = fit_constant(u, structures, criterion=criterion)
  return {
    name: ConstantSampler(fitted, arm) for arm, name in SAMPLER_NAMES.items()
  }
