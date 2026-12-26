"""The vine truths: a conditional R-vine, simplified or not on its structure.

**Structure.** ``pyvinecopulib.RVineStructure.sample(d)``, the algorithm of
Joe, Cooke and Kurowicka (2011) (Joe 2014, Algorithm 13): uniform over the
regular vines on ``d`` labeled variables, which the tests check by counting
the edge sets of draws at ``d = 4`` and ``d = 5``.

**Pairs.** Each edge draws, uniformly and independently, a family from
:data:`~._pairs.FAMILIES`, a rotation from :data:`~._pairs.ROTATIONS` (90 and
270 degrees give negative dependence, so about half the pairs do) and a
shape ``r_e`` from :data:`~.shapes.SHAPES`. An edge in tree ``l``
(1-indexed) has ``|tau_e| = 0.05 + (tau_max(l) - 0.05) r_e(s)`` with
``tau_max(l) = max(0.05, 0.70^l)`` (:mod:`~.shapes`).

**Index.** In the simplified vine (``"vine"``) every edge's index is
``s = s_x = (x2 + x3) / 2``. In the non-simplified vine (``"nsvine"``) an
edge in tree ``l >= 2`` has ``s = (1 - lambda) s_x + lambda ubar_e``, where
``ubar_e`` is the mean of its conditioning variables' original-scale values
``u_{D_e}`` and ``lambda`` is ``conditioning_weight`` (``1/2``). At
``lambda = 0`` it is the simplified vine exactly, from the same draws.

**Constant dependence.** With ``constant_dependence`` every edge's shape is
the constant one, ``r(s) = 1/2``, so no pair copula depends on ``x``. The
shapes are still drawn and then replaced, so the truth shares every other
draw -- margins, structure, families, rotations -- with the one drawn from
the same seed without it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvinecopulib as pv
import torch

from npcc.experiments.dgps import _rvine
from npcc.experiments.dgps._pairs import (
  FAMILIES,
  ROTATIONS,
  bicop_and_sign,
  tau_to_parameter,
)
from npcc.experiments.dgps.base import N_COVARIATES, CopulaDGP
from npcc.experiments.dgps.margins import (
  NOISES,
  LocationScaleMargins,
  as_numpy,
  draw_margins,
)
from npcc.experiments.dgps.shapes import (
  SHAPES,
  TAU_MIN,
  covariate_index,
  in_range,
  tau_max,
)


@dataclass(frozen=True)
class VineEdge:
  """One true pair copula: family, rotation and the shape of its tau.

  Attributes
  ----------
  family : str
      One of :data:`~._pairs.FAMILIES`.
  rotation : int
      One of :data:`~._pairs.ROTATIONS`.
  shape : str
      One of :data:`~.shapes.SHAPES`.
  """

  family: str
  rotation: int
  shape: str


class VineDGP(CopulaDGP):
  """A conditional R-vine copula on location-scale margins.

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
  conditioning_weight : float, default 0.0
      ``lambda`` in ``[0, 1]``; ``0`` is the simplified vine.
  p : int, default N_COVARIATES
      The covariate dimension.
  """

  def __init__(
    self,
    name: str,
    margins: LocationScaleMargins,
    structure: pv.RVineStructure,
    edges: tuple[tuple[VineEdge, ...], ...],
    *,
    conditioning_weight: float = 0.0,
    p: int = N_COVARIATES,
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
    if not 0.0 <= conditioning_weight <= 1.0:
      raise ValueError(
        "VineDGP: conditioning_weight must lie in [0, 1]; got "
        f"{conditioning_weight}"
      )
    self.structure = structure
    self.edges = edges
    self.conditioning_weight = conditioning_weight
    carriers = [
      [bicop_and_sign(e.family, e.rotation) for e in row] for row in edges
    ]
    self._pairs = [[c for c, _ in row] for row in carriers]
    self._signs = [[s for _, s in row] for row in carriers]

  def edge_tau(
    self, tree: int, edge: int, s_x: np.ndarray, u_cond: np.ndarray
  ) -> np.ndarray:
    """Signed Kendall's tau of pair ``(tree, edge)`` per row.

    Parameters
    ----------
    tree, edge : int
        The pair's zero-based tree and edge.
    s_x : numpy.ndarray
        The covariates' index ``(x2 + x3) / 2``, ``(n,)``.
    u_cond : numpy.ndarray
        The conditioning variables' values, ``(n, tree)``.

    Returns
    -------
    numpy.ndarray
        ``(n,)``; negative for a 90 or 270 degree rotation.
    """
    spec = self.edges[tree][edge]
    s = s_x
    if tree >= 1 and self.conditioning_weight > 0.0:
      lam = self.conditioning_weight
      s = (1.0 - lam) * s_x + lam * u_cond.mean(axis=1)
    tau = in_range(TAU_MIN, tau_max(tree + 1), spec.shape, s)
    sign = -1.0 if spec.rotation in (90, 270) else 1.0
    return sign * tau

  def _parameter_fn(self, x: np.ndarray) -> _rvine.ParameterFn:
    s_x = covariate_index(x)

    def parameters(tree: int, edge: int, u_cond: np.ndarray) -> np.ndarray:
      tau = np.abs(self.edge_tau(tree, edge, s_x, u_cond))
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

  def _copula_from_uniforms(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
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
          {"family": e.family, "rotation": e.rotation, "shape": e.shape}
          for e in row
        ]
        for row in self.edges
      ],
      "location_slopes": list(self.margins.location_slopes),
      "log_scale_slopes": list(self.margins.log_scale_slopes),
      "noises": list(self.margins.noises),
      "conditioning_weight": self.conditioning_weight,
    }


def draw_vine_dgp(
  d: int,
  *,
  seed: int,
  name: str = "vine",
  conditioning_weight: float = 0.0,
  families: tuple[str, ...] = FAMILIES,
  rotations: tuple[int, ...] = ROTATIONS,
  shapes: tuple[str, ...] = SHAPES,
  n_covariates: int = N_COVARIATES,
  location_slope_max: float = 2.0,
  log_scale_slope_max: float = 1.0,
  noises: tuple[str, ...] = NOISES,
  constant_dependence: bool = False,
) -> VineDGP:
  """Draw one vine truth, simplified unless ``conditioning_weight > 0``.

  The draws, from ``numpy.random.default_rng(seed)`` in this order: the
  margins (:func:`~.margins.draw_margins`), a structure seed, then per tree
  the edges' family, rotation and shape indices. The simplified and the
  non-simplified vine drawn with one seed therefore share every draw and
  differ only in ``lambda``, and the truth drawn with
  ``constant_dependence`` shares them with the one drawn without it.

  Parameters
  ----------
  d : int
      The number of variables, at least 2.
  seed : int
      The truth's seed.
  name : str, default "vine"
      The truth's label.
  conditioning_weight : float, default 0.0
      ``lambda`` of the non-simplified vine.
  families : tuple of str, default FAMILIES
      The pair families drawn from.
  rotations : tuple of int, default ROTATIONS
      The rotations drawn from; ``(0,)`` gives positive dependence only.
  shapes : tuple of str, default SHAPES
      The shapes drawn from.
  n_covariates : int, default N_COVARIATES
      The covariate dimension.
  location_slope_max, log_scale_slope_max : float
      The margins' slope bounds.
  noises : tuple of str, default NOISES
      The margins' error laws, cycled.
  constant_dependence : bool, default False
      Whether every edge's shape is replaced, once drawn, by the constant
      one, so that no pair copula depends on ``x``.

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
    (shapes, SHAPES, "shapes"),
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
    shp = rng.integers(len(shapes), size=k)
    # The shapes are drawn whatever the flag says, so that every later draw
    # stays where it is without it.
    drawn = [shapes[int(g)] for g in shp]
    if constant_dependence:
      drawn = ["constant"] * k
    edges.append(
      tuple(
        VineEdge(families[int(f)], rotations[int(r)], g)
        for f, r, g in zip(fam, rot, drawn, strict=True)
      )
    )
  return VineDGP(
    name,
    margins,
    structure,
    tuple(edges),
    conditioning_weight=conditioning_weight,
    p=n_covariates,
  )
