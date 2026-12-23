"""Truths for the rebuilt simulation study: exact densities and samplers.

Three conditional copula DGPs on location-scale margins
(:mod:`~npcc.experiments.dgps.margins`), each a :class:`ConditionalDGP`:

* ``"A"``: a conditional R-vine, simplified on its own structure
  (:mod:`~npcc.experiments.dgps.vine`);
* ``"B"``: the same with pair copulas that also depend on their conditioning
  values;
* ``"C"``: a mixture of two Gaussian copulas weighted by ``x1``
  (:mod:`~npcc.experiments.dgps.mixture`).

:func:`draw_dgp` draws one of them from a seed; ``fixed_x`` turns it into the
unconditional (``p = 0``) truth at one covariate value. The seasonal
time-series truth of S3 is :class:`SeasonalRegimeSeries`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from npcc.experiments.dgps.base import (
  ConditionalDGP,
  CopulaDGP,
  FixedCovariateDGP,
)
from npcc.experiments.dgps.margins import NOISES, LocationScaleMargins
from npcc.experiments.dgps.mixture import GaussianMixtureDGP, draw_mixture_dgp
from npcc.experiments.dgps.timeseries import (
  TEST_DAYS,
  TRAIN_DAYS,
  OneStepLaw,
  SeasonalRegimeSeries,
  draw_series_dgp,
)
from npcc.experiments.dgps.vine import REGIMES, VineDGP, draw_vine_dgp

#: The kinds :func:`draw_dgp` draws.
KINDS: tuple[str, ...] = ("A", "B", "C")

#: ``gamma`` of DGP B when the caller does not set ``conditioning_effect``.
DEFAULT_CONDITIONING_EFFECT: float = 0.4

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
      The truth's seed, e.g. ``derive_seed(experiment, dgp, d, rep)``.
  fixed_x : mapping of str to float, optional
      When given, the unconditional truth at this covariate value, with
      ``p = 0``. Keys are ``"x1"``, ``"x2"``, ...; a covariate it omits sits
      at :data:`DEFAULT_FIXED_X`.
  **params : Any
      The builder's keyword arguments: :func:`~.vine.draw_vine_dgp` for A
      and B (B defaults ``conditioning_effect`` to
      :data:`DEFAULT_CONDITIONING_EFFECT`; A refuses it), and
      :func:`~.mixture.draw_mixture_dgp` for C.

  Returns
  -------
  ConditionalDGP
      The truth.
  """
  base: CopulaDGP
  match kind:
    case "A":
      if "conditioning_effect" in params:
        raise ValueError(
          "draw_dgp: DGP A is simplified, so it takes no "
          "conditioning_effect; draw kind 'B' for a nonzero one"
        )
      base = draw_vine_dgp(d, seed=seed, name="A", **params)
    case "B":
      params.setdefault("conditioning_effect", DEFAULT_CONDITIONING_EFFECT)
      base = draw_vine_dgp(d, seed=seed, name="B", **params)
    case "C":
      base = draw_mixture_dgp(d, seed=seed, name="C", **params)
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


def draw_test_points(
  dgp: ConditionalDGP,
  *,
  n_x: int,
  m: int,
  generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Draw ``n_x`` covariate vectors and ``m`` truth draws at each.

  Parameters
  ----------
  dgp : ConditionalDGP
      The truth.
  n_x : int
      The number of covariate vectors (the plan's proposal: 20).
  m : int
      The draws per covariate vector (the plan's proposal: 500).
  generator : torch.Generator
      The source of randomness: the covariates are drawn first, then the
      responses.

  Returns
  -------
  tuple of torch.Tensor
      ``x`` of shape ``(n_x * m, p)``, each covariate vector repeated over
      ``m`` consecutive rows, and ``y`` of shape ``(n_x * m, d)``.
  """
  x = dgp.sample_x(n_x, generator).repeat_interleave(m, dim=0)
  return x, dgp.sample(x, generator)


__all__ = [
  "DEFAULT_CONDITIONING_EFFECT",
  "DEFAULT_FIXED_X",
  "KINDS",
  "NOISES",
  "REGIMES",
  "TEST_DAYS",
  "TRAIN_DAYS",
  "ConditionalDGP",
  "CopulaDGP",
  "FixedCovariateDGP",
  "GaussianMixtureDGP",
  "LocationScaleMargins",
  "OneStepLaw",
  "SeasonalRegimeSeries",
  "VineDGP",
  "draw_dgp",
  "draw_mixture_dgp",
  "draw_series_dgp",
  "draw_test_points",
  "draw_vine_dgp",
]
