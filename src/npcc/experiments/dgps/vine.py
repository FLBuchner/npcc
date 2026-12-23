"""DGPs A and B: conditional R-vines, simplified or not on their own structure.

**Structure.** ``pyvinecopulib.RVineStructure.sample(d)``, the algorithm of
Joe, Cooke and Kurowicka (2011) (Joe 2014, Algorithm 13): uniform over the
regular vines on ``d`` labeled variables, which the tests check by counting
the edge sets of draws at ``d = 4`` and ``d = 5``.

**Pairs.** Each edge draws, uniformly and independently, a family from
:data:`~._pairs.FAMILIES`, a rotation from :data:`~._pairs.ROTATIONS` (90 and
270 degrees give negative dependence) and a regime ``tau_e(.)`` from
:data:`REGIMES`, each mapping ``[0, 1]`` into ``[tau_lo, tau_hi]``:

* linear: ``tau_lo + (tau_hi - tau_lo) s``;
* sinusoidal: ``(tau_lo + tau_hi)/2 + (tau_hi - tau_lo)/2 sin(2 pi s)``;
* quadratic: ``tau_lo + (tau_hi - tau_lo) (2 s - 1)^2``;
* constant: ``tau_constant``.

**Tree decay** (``eq:tau-decay``). An edge in tree ``t`` (1-indexed) has
``|tau| = tau_lo + (tau_hi^t - tau_lo) (tau_e(x1) - tau_lo) / (tau_hi -
tau_lo)``, so tree 1 is the regime itself. A ``|tau|`` below ``1e-4`` (trees
past 26 at the default band) is raised to ``1e-4``.

**DGP B.** In trees ``t >= 2`` the tree-decayed ``|tau|`` is multiplied by
``1 + gamma (2 ubar_e - 1)``, where ``ubar_e`` is the mean of the
conditioning variables' original-scale values ``u_{D_e}`` and ``gamma`` is
``conditioning_effect``. At ``gamma = 0`` it is DGP A exactly; at the default
``gamma = 0.4`` and ``tau_hi = 0.7`` every ``|tau|`` stays below
``1.4 * 0.49 = 0.686``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyvinecopulib as pv
import torch

from npcc.experiments.dgps import _rvine
from npcc.experiments.dgps._pairs import (
  FAMILIES,
  ROTATIONS,
  TAU_MIN,
  bicop_and_sign,
  tau_to_parameter,
)
from npcc.experiments.dgps.base import CopulaDGP
from npcc.experiments.dgps.margins import (
  NOISES,
  LocationScaleMargins,
  as_numpy,
  draw_margins,
)

#: The tau regimes an edge draws from, in the order it draws them by index.
REGIMES: tuple[str, ...] = ("linear", "sinusoidal", "quadratic", "constant")


@dataclass(frozen=True)
class VineEdge:
  """One true pair copula: family, rotation and tau regime.

  Attributes
  ----------
  family : str
      One of :data:`~._pairs.FAMILIES`.
  rotation : int
      One of :data:`~._pairs.ROTATIONS`.
  regime : str
      One of :data:`REGIMES`.
  """

  family: str
  rotation: int
  regime: str


@dataclass(frozen=True)
class TauBand:
  """The regimes' common range and the constant regime's value.

  Attributes
  ----------
  lo : float, default 0.05
      ``tau_lo``.
  hi : float, default 0.70
      ``tau_hi``.
  constant : float, default 0.5
      The constant regime's tau.
  """

  lo: float = 0.05
  hi: float = 0.70
  constant: float = 0.5

  def regime(self, name: str, s: np.ndarray) -> np.ndarray:
    """Tree-1 ``|tau|`` of regime ``name`` at ``s`` in ``[0, 1]``.

    Parameters
    ----------
    name : str
        One of :data:`REGIMES`.
    s : numpy.ndarray
        The regime's argument, ``x1``.

    Returns
    -------
    numpy.ndarray
        The shape of ``s``, clipped into ``[lo, hi]``.
    """
    lo, hi = self.lo, self.hi
    match name:
      case "linear":
        tau = lo + (hi - lo) * s
      case "sinusoidal":
        tau = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(2.0 * math.pi * s)
      case "quadratic":
        tau = lo + (hi - lo) * (2.0 * s - 1.0) ** 2
      case "constant":
        tau = np.full_like(s, self.constant)
      case _:
        raise ValueError(f"regime must be one of {REGIMES}; got {name!r}")
    return np.clip(tau, lo, hi)

  def decayed(self, name: str, tree: int, s: np.ndarray) -> np.ndarray:
    """``|tau|`` of a tree-``tree`` (1-indexed) edge, ``eq:tau-decay``.

    Parameters
    ----------
    name : str
        One of :data:`REGIMES`.
    tree : int
        The 1-indexed tree.
    s : numpy.ndarray
        The regime's argument, ``x1``.

    Returns
    -------
    numpy.ndarray
        The shape of ``s``.
    """
    base = self.regime(name, s)
    return self.lo + (self.hi**tree - self.lo) * (base - self.lo) / (
      self.hi - self.lo
    )


class VineDGP(CopulaDGP):
  """A conditional R-vine copula on location-scale margins (DGP A or B).

  Parameters
  ----------
  name : str
      The truth's label.
  margins : LocationScaleMargins
      The true margins.
  structure : pyvinecopulib.RVineStructure
      The vine's structure.
  edges : tuple of tuple of VineEdge
      One edge per pair, ``[tree][edge]`` as in
      ``pyvinecopulib.Vinecop.from_structure``.
  band : TauBand
      The regimes' range.
  conditioning_effect : float, default 0.0
      ``gamma`` of DGP B, in ``[0, 1)``; ``0`` is DGP A.
  p : int, default 3
      The covariate dimension.
  """

  def __init__(
    self,
    name: str,
    margins: LocationScaleMargins,
    structure: pv.RVineStructure,
    edges: tuple[tuple[VineEdge, ...], ...],
    band: TauBand,
    *,
    conditioning_effect: float = 0.0,
    p: int = 3,
  ) -> None:
    super().__init__(name, margins, p)
    d = margins.d
    if int(structure.dim) != d:
      raise ValueError(
        f"VineDGP: structure must have dimension {d}; got {structure.dim}"
      )
    if len(edges) != d - 1 or any(
      len(row) != d - t - 1 for t, row in enumerate(edges)
    ):
      raise ValueError(
        f"VineDGP: edges must hold d - t - 1 pairs in tree t for d = {d}; got "
        f"{[len(row) for row in edges]}"
      )
    if not 0.0 <= conditioning_effect < 1.0:
      raise ValueError(
        "VineDGP: conditioning_effect must lie in [0, 1); got "
        f"{conditioning_effect}"
      )
    self.structure = structure
    self.edges = edges
    self.band = band
    self.conditioning_effect = conditioning_effect
    carriers = [
      [bicop_and_sign(e.family, e.rotation) for e in row] for row in edges
    ]
    self._pairs = [[c for c, _ in row] for row in carriers]
    self._signs = [[s for _, s in row] for row in carriers]

  def edge_tau(
    self, tree: int, edge: int, x1: np.ndarray, u_cond: np.ndarray
  ) -> np.ndarray:
    """Signed Kendall's tau of pair ``(tree, edge)`` per row.

    Parameters
    ----------
    tree, edge : int
        The pair's zero-based tree and edge.
    x1 : numpy.ndarray
        The covariate driving the dependence, ``(n,)``.
    u_cond : numpy.ndarray
        The conditioning variables' values, ``(n, tree)``.

    Returns
    -------
    numpy.ndarray
        ``(n,)``; negative for a 90 or 270 degree rotation.
    """
    spec = self.edges[tree][edge]
    tau = self.band.decayed(spec.regime, tree + 1, x1)
    if tree >= 1 and self.conditioning_effect > 0.0:
      ubar = u_cond.mean(axis=1)
      tau = tau * (1.0 + self.conditioning_effect * (2.0 * ubar - 1.0))
    sign = -1.0 if spec.rotation in (90, 270) else 1.0
    return sign * tau

  def _parameter_fn(self, x: np.ndarray) -> _rvine.ParameterFn:
    x1 = x[:, 0]

    def parameters(tree: int, edge: int, u_cond: np.ndarray) -> np.ndarray:
      # Past d = 27 the deepest trees fall below TAU_MIN; such pairs are
      # independence to every digit an estimator could resolve.
      tau = np.maximum(np.abs(self.edge_tau(tree, edge, x1, u_cond)), TAU_MIN)
      family = self.edges[tree][edge].family
      theta = self._signs[tree][edge] * tau_to_parameter(family, tau)
      return theta.reshape(-1, 1)

    return parameters

  def _copula_logpdf(self, u: np.ndarray, x: np.ndarray) -> np.ndarray:
    out, _ = _rvine.logpdf(
      self.structure, self._pairs, self._parameter_fn(x), u
    )
    return out

  def rosenblatt(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Rosenblatt transform of ``u`` under ``C(. | x)``.

    Parameters
    ----------
    u : torch.Tensor
        Copula-scale points, ``(n, d)``.
    x : torch.Tensor
        Covariates, ``(n, p)``.

    Returns
    -------
    torch.Tensor
        ``(n, d)``, independent uniforms when ``u`` is drawn from the truth.
    """
    un, xn = as_numpy(u), as_numpy(x)
    _, ros = _rvine.logpdf(
      self.structure, self._pairs, self._parameter_fn(xn), un
    )
    return torch.from_numpy(ros)

  def _copula_sample(
    self, x: np.ndarray, generator: torch.Generator
  ) -> np.ndarray:
    n = x.shape[0]
    w = torch.rand((n, self.d), generator=generator, dtype=torch.float64)
    # torch.rand is in [0, 1); 0 would be an infinite quantile.
    w = w.clamp(min=float(np.finfo(np.float64).tiny)).numpy()
    return _rvine.inverse_rosenblatt(
      self.structure, self._pairs, self._parameter_fn(x), w
    )

  def to_dict(self) -> dict[str, object]:
    """A JSON-serializable record of the truth.

    Returns
    -------
    dict
        The structure matrix, the edges, the margins and the settings.
    """
    return {
      "name": self.name,
      "d": self.d,
      "matrix": np.asarray(self.structure.matrix).tolist(),
      "edges": [
        [
          {"family": e.family, "rotation": e.rotation, "regime": e.regime}
          for e in row
        ]
        for row in self.edges
      ],
      "location_slopes": list(self.margins.location_slopes),
      "log_scale_slopes": list(self.margins.log_scale_slopes),
      "noises": list(self.margins.noises),
      "tau_lo": self.band.lo,
      "tau_hi": self.band.hi,
      "tau_constant": self.band.constant,
      "conditioning_effect": self.conditioning_effect,
    }


def draw_vine_dgp(
  d: int,
  *,
  seed: int,
  name: str = "A",
  conditioning_effect: float = 0.0,
  tau_lo: float = 0.05,
  tau_hi: float = 0.70,
  tau_constant: float = 0.5,
  families: tuple[str, ...] = FAMILIES,
  rotations: tuple[int, ...] = ROTATIONS,
  regimes: tuple[str, ...] = REGIMES,
  n_covariates: int = 3,
  location_slope_max: float = 2.0,
  log_scale_slope_max: float = 1.0,
  noises: tuple[str, ...] = NOISES,
) -> VineDGP:
  """Draw one vine truth (DGP A, or B with ``conditioning_effect > 0``).

  The draws, from ``numpy.random.default_rng(seed)`` in this order: the
  margins (:func:`~.margins.draw_margins`), a structure seed, then per tree
  the edges' family, rotation and regime indices. A and B drawn with one
  seed therefore share every draw and differ only in ``gamma``.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seed : int
      The truth's seed.
  name : str, default "A"
      The truth's label.
  conditioning_effect : float, default 0.0
      ``gamma`` of DGP B.
  tau_lo, tau_hi, tau_constant : float
      The regimes' range and the constant regime's value.
  families : tuple of str, default FAMILIES
      The pair families drawn from.
  rotations : tuple of int, default ROTATIONS
      The rotations drawn from; ``(0,)`` gives positive dependence only.
  regimes : tuple of str, default REGIMES
      The tau regimes drawn from.
  n_covariates : int, default 3
      The covariate dimension.
  location_slope_max, log_scale_slope_max : float
      The margins' slope bounds.
  noises : tuple of str, default NOISES
      The margins' error laws, cycled.

  Returns
  -------
  VineDGP
      The truth.
  """
  if d < 2:
    raise ValueError(f"draw_vine_dgp: d must be >= 2; got {d}")
  for value, allowed, what in (
    (families, FAMILIES, "families"),
    (rotations, ROTATIONS, "rotations"),
    (regimes, REGIMES, "regimes"),
  ):
    bad = [v for v in value if v not in allowed]
    if bad or not value:
      raise ValueError(
        f"draw_vine_dgp: {what} must be a non-empty subset of {allowed}; got "
        f"{value}"
      )
  rng = np.random.default_rng(seed)
  margins = draw_margins(
    d,
    rng,
    location_slope_max=location_slope_max,
    log_scale_slope_max=log_scale_slope_max,
    noises=noises,
  )
  structure_seed = int(rng.integers(1, 2**31 - 1))
  structure = pv.RVineStructure.sample(d, seeds=[structure_seed])
  edges: list[tuple[VineEdge, ...]] = []
  for tree in range(d - 1):
    k = d - tree - 1
    fam = rng.integers(len(families), size=k)
    rot = rng.integers(len(rotations), size=k)
    reg = rng.integers(len(regimes), size=k)
    edges.append(
      tuple(
        VineEdge(families[int(f)], rotations[int(r)], regimes[int(g)])
        for f, r, g in zip(fam, rot, reg, strict=True)
      )
    )
  return VineDGP(
    name,
    margins,
    structure,
    tuple(edges),
    TauBand(lo=tau_lo, hi=tau_hi, constant=tau_constant),
    conditioning_effect=conditioning_effect,
    p=n_covariates,
  )
