"""Truths for the rebuilt simulation study: exact densities and samplers.

Three conditional copula truths on location-scale margins
(:mod:`~npcc.experiments.dgps.margins`), each a :class:`ConditionalDGP`, in
the paper's order:

* ``"mixture"``: a Gaussian and a reflected Clayton copula mixed with a
  covariate-dependent weight, not a vine (:mod:`~npcc.experiments.dgps.mixture`);
* ``"vine"``: a conditional R-vine, simplified on its own structure
  (:mod:`~npcc.experiments.dgps.vine`);
* ``"nsvine"``: the same with pair copulas that also depend on their
  conditioning values.

:func:`draw_dgp` draws one of them from a seed; ``fixed_x`` turns it into the
unconditional (``p = 0``) truth at one covariate value, and
:func:`sobol_test_points` draws its test design. The seasonal time-series
truth of S3 is :class:`SeasonalRegimeSeries`, drawn by
:func:`draw_series_dgp`; its exact one-step-ahead laws are a
:class:`OneStepLaw`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

from npcc.experiments.dgps.base import (
  N_COVARIATES,
  ConditionalDGP,
  CopulaDGP,
  FixedCovariateDGP,
)
from npcc.experiments.dgps.margins import NOISES, LocationScaleMargins
from npcc.experiments.dgps.mixture import MixtureDGP, draw_mixture_dgp
from npcc.experiments.dgps.shapes import SHAPES
from npcc.experiments.dgps.timeseries import (
  TEST_DAYS,
  TRAIN_DAYS,
  OneStepLaw,
  SeasonalRegimeSeries,
  draw_series_dgp,
)
from npcc.experiments.dgps.vine import VineDGP, draw_vine_dgp

#: The kinds :func:`draw_dgp` draws, in the paper's order.
KINDS: tuple[str, ...] = ("mixture", "vine", "nsvine")

#: ``lambda`` of the non-simplified vine when the caller does not set
#: ``conditioning_weight``.
DEFAULT_CONDITIONING_WEIGHT: float = 0.5

#: The covariate value of the unconditional truths, per covariate not given.
DEFAULT_FIXED_X: float = 0.5


def draw_dgp(
  kind: str,
  d: int,
  *,
  seed: int,
  fixed_x: Mapping[str, float] | None = None,
  **params: Any,  # noqa: ANN401 - settings of several types, forwarded to a typed builder
) -> ConditionalDGP:
  """Draw one truth of ``kind`` in dimension ``d`` from ``seed``.

  Parameters
  ----------
  kind : str
      One of :data:`KINDS`.
  d : int
      The number of variables.
  seed : int
      The truth's seed, e.g. ``derive_seed(experiment, kind, d, rep)``.
  fixed_x : mapping of str to float, optional
      When given, the unconditional truth at this covariate value, with
      ``p = 0``. Keys are ``"x1"``, ``"x2"``, ...; a covariate it omits sits
      at :data:`DEFAULT_FIXED_X`, so ``{}`` is S2's ``x = (1/2, ..., 1/2)``.
  **params : Any
      The builder's keyword arguments: :func:`~.mixture.draw_mixture_dgp`
      for ``"mixture"``, :func:`~.vine.draw_vine_dgp` for ``"vine"`` (which
      refuses ``conditioning_weight``) and ``"nsvine"`` (which defaults it to
      :data:`DEFAULT_CONDITIONING_WEIGHT`).

  Returns
  -------
  ConditionalDGP
      The truth.
  """
  base: CopulaDGP
  match kind:
    case "mixture":
      base = draw_mixture_dgp(d, seed=seed, name=kind, **params)
    case "vine":
      if "conditioning_weight" in params:
        raise ValueError(
          "draw_dgp: the 'vine' truth is simplified, so it takes no "
          "conditioning_weight; draw kind 'nsvine' for a nonzero one"
        )
      base = draw_vine_dgp(d, seed=seed, name=kind, **params)
    case "nsvine":
      params.setdefault("conditioning_weight", DEFAULT_CONDITIONING_WEIGHT)
      base = draw_vine_dgp(d, seed=seed, name=kind, **params)
    case _:
      raise ValueError(f"draw_dgp: kind must be one of {KINDS}; got {kind!r}")
  if fixed_x is None:
    return base
  names = [f"x{k + 1}" for k in range(base.p)]
  unknown = sorted(set(fixed_x) - set(names))
  if unknown:
    raise ValueError(
      f"draw_dgp: fixed_x keys must be among {names}; got {unknown}"
    )
  x0 = tuple(float(fixed_x.get(k, DEFAULT_FIXED_X)) for k in names)
  return FixedCovariateDGP(base, x0)


def sobol_test_points(
  dgp: ConditionalDGP, *, m: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Draw ``m`` test points ``(X, Y)`` from a scrambled Sobol sequence.

  Each point is one coordinate vector of a ``p + n_uniforms``-dimensional
  Sobol sequence from :class:`scipy.stats.qmc.Sobol` with ``scramble=True``,
  which applies a random linear matrix scramble and a digital shift
  (Matousek's affine scrambling; scipy has no nested Owen scrambling), seeded
  with ``numpy.random.default_rng(seed)``. Every scrambled point is uniform on
  the unit cube, so the KL estimate is unbiased, and no point sits at the
  origin. The first ``p`` coordinates are ``X``; the rest map to ``Y | X``
  through :meth:`ConditionalDGP.from_uniforms`: the copula's inverse
  Rosenblatt transform (the non-simplified pairs included), then the
  margins' quantiles, with the mixture's component picked by its last
  coordinate.

  Parameters
  ----------
  dgp : ConditionalDGP
      The truth.
  m : int
      The number of points. The sequence is generated in order, so the first
      ``2^k`` points of one call are the points of a call with ``m = 2^k``
      and the same seed: the nested sizes ``2^11, ..., 2^14`` of the design
      are prefixes of one draw. A power of 2 keeps the sequence balanced.
  seed : int
      The scrambling seed, one per (DGP, d, repetition), e.g.
      ``derive_seed(experiment, kind, d, rep, "test")``.

  Returns
  -------
  tuple of torch.Tensor
      ``x`` of shape ``(m, p)`` and ``y`` of shape ``(m, d)``.
  """
  if m < 1:
    raise ValueError(f"sobol_test_points: m must be >= 1; got {m}")
  engine = qmc.Sobol(
    dgp.p + dgp.n_uniforms, scramble=True, rng=np.random.default_rng(seed)
  )
  points = torch.from_numpy(engine.random_base2(int(np.ceil(np.log2(m))))[:m])
  x = points[:, : dgp.p].contiguous()
  return x, dgp.from_uniforms(points[:, dgp.p :].contiguous(), x)


__all__ = [
  "DEFAULT_CONDITIONING_WEIGHT",
  "DEFAULT_FIXED_X",
  "KINDS",
  "NOISES",
  "N_COVARIATES",
  "SHAPES",
  "TEST_DAYS",
  "TRAIN_DAYS",
  "ConditionalDGP",
  "CopulaDGP",
  "FixedCovariateDGP",
  "LocationScaleMargins",
  "MixtureDGP",
  "OneStepLaw",
  "SeasonalRegimeSeries",
  "VineDGP",
  "draw_dgp",
  "draw_mixture_dgp",
  "draw_series_dgp",
  "draw_vine_dgp",
  "sobol_test_points",
]
