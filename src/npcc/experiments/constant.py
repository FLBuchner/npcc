"""Constant copulas: references whose dependence ignores the covariates.

Every study scores its conditional copulas against copulas that are fitted
once, on the training pseudo-observations the other arms are fitted on, and
that do not move with the covariates. They answer whether the copula has to
be conditional at all.

- **The constant vine** (:data:`VINE`), a main reference: an
  equal-weight mixture of simplified vines, one per structure of the
  cell's vine arm, in the vine arm's order. Each pair copula's family is
  selected among :data:`FAMILIES`, parametric and TLL, by a criterion the
  caller names (``"bic"`` or ``"aic"``, pyvinecopulib's
  ``selection_criterion``; there is no default), and none reads a
  covariate. Every other control is pyvinecopulib's default. Each member
  is a density, so the mixture is one and is never corrected for mass.
- **The Gaussian copula** (:data:`GAUSSIAN`), a main reference: the
  correlation matrix of the normal scores ``Phi^{-1}(u)`` of the same rows,
  with no average.
- **The TLL vine** (:data:`TLL_VINE`), a supplement reference: TLL pair
  copulas on the vine arm's first structure, Dissmann's, as the S2 study
  fits its TLL vine.

**One recursion.** Both vines are fitted and evaluated by
:class:`TreeVine`, tree by tree over the given structure: each pair copula
is selected by ``pyvinecopulib.Bicop`` on its edge's arguments, every
argument of every tree is clamped into ``[eps, 1 - eps]``, ``eps``
:data:`EPS`, the clamp the chain and the vine apply to theirs
(:class:`~npcc.core.FitControlsRosenblattBicop`'s ``eps``), and the log
densities of the pairs are added. pyvinecopulib's own vine recursion clamps
at ``1e-10`` and multiplies densities. Where no clamp acts the two agree.

**The families.** :data:`FAMILIES` is pyvinecopulib's default set without
:data:`EXCLUDED_FAMILIES`, the BB families. In pyvinecopulib 1.0.0 their
densities or h-functions are wrong at arguments inside ``[eps, 1 - eps]``:
NaN, a density at the floor of ``float64`` where the exact one is
moderate, or an h-function of 1 where the exact one is ``1e-5``.
``Bicop.select`` skips a point whose density is NaN, so such a family can
win a selection it should lose. ``scripts/paper/const_copula_screen/``
holds a reproducer and the screen that compared the lists with and without
them.

A density of zero, or one that is not finite, is returned as it is,
``-inf`` or ``nan`` on the log scale: the callers report it and never floor
it; so is a pair density at the floor of ``float64``, which the callers
count (:data:`LOG_FLOOR`). The uniforms a draw is made from are used as
given. :func:`fit_constant` fits the copulas, and :class:`ConstantCopulas`
evaluates their log densities and draws from the vine and the Gaussian
copula by inverse Rosenblatt transforms of uniforms the caller gives, so
that they share another arm's random numbers. :class:`ConstantSampler` and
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
import pandas as pd
import pyvinecopulib as pv
from scipy import special

from npcc.core import FitControlsRosenblattBicop

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

__all__ = [
  "ARMS",
  "CRITERIA",
  "EPS",
  "EXCLUDED_FAMILIES",
  "FAMILIES",
  "GAUSSIAN",
  "LOG_FLOOR",
  "SAMPLED",
  "SAMPLER_NAMES",
  "SELECTION_CRITERION",
  "TLL_VINE",
  "VINE",
  "ConstantCopulas",
  "ConstantSampler",
  "GaussianCopula",
  "TreeVine",
  "complete_rows",
  "constant_samplers",
  "fit_constant",
  "fit_mixture",
  "fit_tll_vine",
  "log_mean_exp",
  "pair_table_csv",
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
#: on the screen's 30 truths, AIC otherwise. On the corrected evaluation
#: (:class:`TreeVine`, :data:`FAMILIES`) the screen gave BIC - AIC =
#: +0.0059 (SE 0.0026): AIC.
#: ``scripts/paper/const_copula_screen/rule_corrected.py`` computes it, and
#: ``summaries/const_copula_screen_corrected_2026-12-26/rule.txt`` records
#: it. Written out here so that no change of pyvinecopulib's default can
#: change it.
SELECTION_CRITERION = "aic"
#: How far inside the unit interval every argument is kept: the clamp of
#: the chain's and the vine's pair copulas, their controls' default.
EPS: float = FitControlsRosenblattBicop.eps
_F = pv.BicopFamily
#: The families left out of pyvinecopulib's default set: their densities or
#: h-functions are wrong inside ``[EPS, 1 - EPS]`` in pyvinecopulib 1.0.0
#: (``scripts/paper/const_copula_screen/reproducer.py``). Leaving them out
#: costs the averaged vine 0.0008 (SE 0.0009) of divergence on the screen's
#: 30 truths, within the two SE the coordinator's rule allowed
#: (``summaries/const_copula_screen_corrected_2026-12-26/rule.txt``).
EXCLUDED_FAMILIES: tuple[pv.BicopFamily, ...] = (_F.bb1, _F.bb6, _F.bb7, _F.bb8)
#: The constant vine's candidate families: pyvinecopulib 1.0.0's default set
#: without :data:`EXCLUDED_FAMILIES`, written out so that no change of the
#: library's default can change it.
FAMILIES: tuple[pv.BicopFamily, ...] = (
  _F.indep,
  _F.gaussian,
  _F.student,
  _F.clayton,
  _F.gumbel,
  _F.frank,
  _F.joe,
  _F.tawn,
  _F.tll,
)
#: The log of the smallest normal ``float64``, where pyvinecopulib floors a
#: pair density; a pair log density within one unit of it is counted as at
#: the floor, since no density a fit selects is that small where it is
#: computed right.
LOG_FLOOR: float = float(np.log(np.finfo(np.float64).tiny))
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


def _walk(
  structure: pv.RVineStructure,
  u: np.ndarray,
  eps: float,
  pair: Callable[[int, int, np.ndarray], pv.Bicop],
) -> tuple[list[list[pv.Bicop]], np.ndarray]:
  """Walk a simplified vine tree by tree, clamping every pair argument.

  The recursion of vinecopulib's ``Vinecop::pdf``: the variables in the
  structure's order, then per tree and edge the pair of arguments its
  natural-order arrays name, clamped into ``[eps, 1 - eps]``, and both
  h-functions of that pair for the next tree. ``pair(tree, edge, x)``
  gives the edge's pair copula given its ``(n, 2)`` arguments ``x``, so
  that one walk serves the fit and the evaluation.

  Returns
  -------
  tuple of list of list of pyvinecopulib.Bicop and numpy.ndarray
      The pair copulas by tree and edge, and their log densities at the
      rows of ``u``, shape ``(n, pairs)``, in the same order.
  """
  d = u.shape[1]
  order = np.asarray(structure.order, dtype=np.int64) - 1
  h2 = np.clip(np.asarray(u, dtype=np.float64)[:, order], eps, 1.0 - eps)
  h1 = h2.copy()
  trees = int(structure.trunc_lvl)
  copulas: list[list[pv.Bicop]] = []
  logs: list[np.ndarray] = []
  for t in range(trees):
    next1, next2 = h1.copy(), h2.copy()
    copulas.append([])
    for e in range(d - t - 1):
      m = int(structure.min_array(t, e))
      other = h2 if m == int(structure.struct_array(t, e, True)) else h1
      x = np.asfortranarray(
        np.clip(np.column_stack([h2[:, e], other[:, m - 1]]), eps, 1.0 - eps)
      )
      bicop = pair(t, e, x)
      copulas[t].append(bicop)
      with np.errstate(divide="ignore", invalid="ignore"):
        logs.append(np.log(np.asarray(bicop.pdf(x), dtype=np.float64)))
      if t + 1 < trees:
        next1[:, e] = np.asarray(bicop.hfunc1(x))
        next2[:, e] = np.asarray(bicop.hfunc2(x))
    h1, h2 = next1, next2
  pairs = np.column_stack(logs) if logs else np.zeros((len(u), 0))
  return copulas, pairs


def _broken(pair_logs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Per row: some pair log density not finite; some finite, at the floor."""
  finite = np.isfinite(pair_logs)
  with np.errstate(invalid="ignore"):
    floor = np.asarray((finite & (pair_logs <= LOG_FLOOR + 1.0)).any(axis=1))
  return np.asarray((~finite).any(axis=1)), floor


@dataclass(frozen=True)
class TreeVine:
  """A simplified vine fitted and evaluated tree by tree, clamped.

  Every pair argument of every tree is clamped into ``[eps, 1 - eps]``
  and the pairs' log densities are added (the module's *One recursion*).

  Attributes
  ----------
  structure : pyvinecopulib.RVineStructure
      The structure.
  pair_copulas : tuple of tuple of pyvinecopulib.Bicop
      The pair copulas by tree and edge, as pyvinecopulib indexes them.
  eps : float, default=1e-6
      The clamp of every pair argument.
  train_nonfinite : int, default=0
      The training rows at which some fitted pair's log density is not
      finite.
  train_floor : int, default=0
      The training rows at which some fitted pair's log density is at
      :data:`LOG_FLOOR`.
  """

  structure: pv.RVineStructure
  pair_copulas: tuple[tuple[pv.Bicop, ...], ...]
  eps: float = EPS
  train_nonfinite: int = 0
  train_floor: int = 0

  @classmethod
  def from_data(
    cls,
    u: np.ndarray,
    controls: pv.FitControlsBicop,
    *,
    structure: pv.RVineStructure,
    eps: float = EPS,
  ) -> TreeVine:
    """Select every pair copula on its edge's arguments, tree by tree.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        The training pseudo-observations, complete.
    controls : pyvinecopulib.FitControlsBicop
        Every edge's selection controls: its families and criterion.
    structure : pyvinecopulib.RVineStructure
        The structure, on ``d`` variables.
    eps : float, default=1e-6
        The clamp of every pair argument.

    Returns
    -------
    TreeVine
        The fitted vine.

    Raises
    ------
    ValueError
        If the structure is not on the ``d`` variables of ``u``.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or int(structure.dim) != u.shape[1]:
      raise ValueError(
        f"structure must be on the d variables of u; got dimension "
        f"{int(structure.dim)} for shape {u.shape}"
      )

    def select(tree: int, edge: int, x: np.ndarray) -> pv.Bicop:
      del tree, edge
      return pv.Bicop.from_data(x, controls=controls)

    copulas, logs = _walk(structure, u, eps, select)
    nonfinite, floor = _broken(logs)
    return cls(
      structure=structure,
      pair_copulas=tuple(tuple(tree) for tree in copulas),
      eps=eps,
      train_nonfinite=int(nonfinite.sum()),
      train_floor=int(floor.sum()),
    )

  def pair_logpdf(self, u: np.ndarray) -> np.ndarray:
    """Every pair copula's log density at each row of ``u``.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    numpy.ndarray, shape (n, pairs)
        One column per pair, tree by tree and edge by edge.
    """

    def fitted(tree: int, edge: int, x: np.ndarray) -> pv.Bicop:
      del x
      return self.pair_copulas[tree][edge]

    return _walk(self.structure, np.atleast_2d(u), self.eps, fitted)[1]

  def logpdf(self, u: np.ndarray) -> np.ndarray:
    """The vine's log density at each row of ``u``.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    numpy.ndarray, shape (n,)
        The sum of the pairs' log densities.
    """
    return self.pair_logpdf(u).sum(axis=1)

  def broken(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of ``u`` at which some pair's log density is broken.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    tuple of numpy.ndarray of bool, shape (n,) each
        Some pair's log density is not finite; some is at
        :data:`LOG_FLOOR`.
    """
    return _broken(self.pair_logpdf(u))

  def vinecop(self) -> pv.Vinecop:
    """The same vine as pyvinecopulib's, for its inverse Rosenblatt map.

    Returns
    -------
    pyvinecopulib.Vinecop
        The structure and the pair copulas.
    """
    return pv.Vinecop.from_structure(
      structure=self.structure,
      pair_copulas=[list(tree) for tree in self.pair_copulas],
    )

  def pairs(self) -> pd.DataFrame:
    """One row per pair copula.

    Returns
    -------
    pandas.DataFrame
        ``tree``, ``edge``, ``family`` (``pv.BicopFamily``'s name),
        ``rotation``, ``npars`` and ``p1``, ``p2``, ``p3``, the parameters
        in the library's order, missing where the family has fewer. A TLL
        pair has its family alone.
    """
    rows = []
    for t, tree in enumerate(self.pair_copulas):
      for e, bicop in enumerate(tree):
        row: dict[str, object] = {
          "tree": t,
          "edge": e,
          "family": bicop.family.name,
        }
        if bicop.family != pv.BicopFamily.tll:
          values = np.asarray(bicop.parameters, dtype=np.float64).ravel()
          row["rotation"] = int(bicop.rotation)
          row["npars"] = float(bicop.npars)
          row.update({f"p{j + 1}": float(v) for j, v in enumerate(values)})
        rows.append(row)
    columns = ["tree", "edge", "family", "rotation", "npars", "p1", "p2", "p3"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    return table.astype({"rotation": "Int64", "npars": "float64"})


def pair_table_csv(pairs: pd.DataFrame) -> pd.DataFrame:
  """The distinct parametric pair copulas, as an exact-density check reads.

  Parameters
  ----------
  pairs : pandas.DataFrame
      Rows of :meth:`TreeVine.pairs`, of any number of vines.

  Returns
  -------
  pandas.DataFrame
      ``family``, ``rotation``, ``p1``, ``p2``, ``p3``, one row per
      distinct pair copula with parameters: TLL and the independence
      copula are left out.
  """
  columns = ["family", "rotation", "p1", "p2", "p3"]
  kept = pairs[~pairs["family"].isin(["tll", "indep"])]
  return pd.DataFrame(
    kept.reindex(columns=columns).drop_duplicates(ignore_index=True)
  )


def _bicop_controls(
  families: Sequence[pv.BicopFamily], criterion: str
) -> pv.FitControlsBicop:
  """Every edge's controls: pyvinecopulib's defaults but these two."""
  return pv.FitControlsBicop(
    family_set=list(families), selection_criterion=criterion
  )


def fit_mixture(
  u: np.ndarray,
  structures: Sequence[pv.RVineStructure],
  *,
  criterion: str,
  eps: float = EPS,
  families: Sequence[pv.BicopFamily] = FAMILIES,
) -> list[TreeVine]:
  """One simplified vine per structure, families selected by ``criterion``.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The training pseudo-observations; incomplete rows are dropped.
  structures : sequence of pyvinecopulib.RVineStructure
      The structures, in the mixture's order.
  criterion : str
      pyvinecopulib's ``selection_criterion`` among ``families``, one of
      :data:`CRITERIA`.
  eps : float, default=1e-6
      The clamp of every pair argument.
  families : sequence of pyvinecopulib.BicopFamily, default=FAMILIES
      The candidate families; another list serves the screen alone.

  Returns
  -------
  list of TreeVine
      The fitted members, in the order of ``structures``.

  Raises
  ------
  ValueError
      If the criterion is unknown, no structure is given, or one is not on
      ``d`` variables.
  """
  if criterion not in CRITERIA:
    raise ValueError(f"criterion must be one of {CRITERIA}; got {criterion!r}")
  data = complete_rows(u)
  if not structures:
    raise ValueError("structures must hold at least one; got none")
  d = data.shape[1]
  dims = [int(s.dim) for s in structures]
  if any(dim != d for dim in dims):
    raise ValueError(
      f"structures must be on the d = {d} variables of u; got dimensions {dims}"
    )
  controls = _bicop_controls(families, criterion)
  return [
    TreeVine.from_data(data, controls, structure=s, eps=eps) for s in structures
  ]


def fit_tll_vine(
  u: np.ndarray, structure: pv.RVineStructure, *, eps: float = EPS
) -> TreeVine:
  """The TLL vine: TLL pair copulas on one structure.

  Parameters
  ----------
  u : numpy.ndarray, shape (n, d)
      The training pseudo-observations; incomplete rows are dropped.
  structure : pyvinecopulib.RVineStructure
      The structure, the vine arm's first.
  eps : float, default=1e-6
      The clamp of every pair argument.

  Returns
  -------
  TreeVine
      The fitted vine.
  """
  controls = _bicop_controls([pv.BicopFamily.tll], SELECTION_CRITERION)
  return TreeVine.from_data(
    complete_rows(u), controls, structure=structure, eps=eps
  )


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
  members : tuple of TreeVine
      The constant vine mixture's members, in the vine arm's order; empty
      where the mixture was not fitted.
  criterion : str or None
      The criterion the members' families were selected by; ``None``
      without members.
  gaussian : GaussianCopula
      The Gaussian copula.
  tll_vine : TreeVine
      The TLL vine on the first structure.
  eps : float, default=1e-6
      The clip of every argument.
  """

  members: tuple[TreeVine, ...]
  criterion: str | None
  gaussian: GaussianCopula
  tll_vine: TreeVine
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
    return np.stack([m.logpdf(at) for m in self.members])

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
      TLL_VINE: self.tll_vine.logpdf(at),
    }
    if self.members:
      out[VINE] = log_mean_exp(self.member_logpdf(at))
    return {arm: out[arm] for arm in self.arms}

  def broken(self, u: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The rows of ``u`` at which a vine's pair density is broken.

    Parameters
    ----------
    u : numpy.ndarray, shape (n, d)
        Points in the unit cube.

    Returns
    -------
    dict of str to tuple of numpy.ndarray of bool, shape (n,) each
        By label of :attr:`arms`: some pair's log density, of some member,
        is not finite; some is at :data:`LOG_FLOOR`
        (:meth:`TreeVine.broken`). The Gaussian copula's log density is
        closed-form: only its own non-finite values are flagged.
    """
    at = _clipped(u, self.eps)
    gaussian = ~np.isfinite(self.gaussian.logpdf(at))
    out = {
      GAUSSIAN: (gaussian, np.zeros_like(gaussian)),
      TLL_VINE: self.tll_vine.broken(at),
    }
    if self.members:
      flags = [m.broken(at) for m in self.members]
      out[VINE] = (
        np.any([f[0] for f in flags], axis=0),
        np.any([f[1] for f in flags], axis=0),
      )
    return {arm: out[arm] for arm in self.arms}

  def train_broken(self) -> dict[str, tuple[int, int]]:
    """The training rows at which a vine's fitted pair density is broken.

    Returns
    -------
    dict of str to tuple of int
        By vine label of :attr:`arms`: the rows with some pair's log
        density not finite and at :data:`LOG_FLOOR`, summed over the
        mixture's members.
    """
    out = {TLL_VINE: (self.tll_vine.train_nonfinite, self.tll_vine.train_floor)}
    if self.members:
      out[VINE] = (
        sum(m.train_nonfinite for m in self.members),
        sum(m.train_floor for m in self.members),
      )
    return {arm: out[arm] for arm in self.arms if arm in out}

  def pairs(self) -> pd.DataFrame:
    """Every vine's pair copulas, one row each.

    Returns
    -------
    pandas.DataFrame
        ``arm`` (:data:`VINE` or :data:`TLL_VINE`), ``member`` and the
        columns of :meth:`TreeVine.pairs`.
    """
    vines = [(VINE, j, m) for j, m in enumerate(self.members)]
    vines.append((TLL_VINE, 0, self.tll_vine))
    table = pd.concat(
      [v.pairs().assign(arm=arm, member=j) for arm, j, v in vines],
      ignore_index=True,
    )
    return pd.DataFrame(table[["arm", "member", *table.columns[:-2]]])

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
        out[pick] = np.asarray(member.vinecop().inverse_rosenblatt(at[pick]))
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
