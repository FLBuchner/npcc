"""Recalibrated independence: ``d`` factors, each one score on the covariates.

Its subject is the internal :mod:`npcc.experiments.study._recal`, fitted with
the hermetic ``linear-gaussian`` backend, whose fits are deterministic.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from npcc.core import FitControlsRosenblattBicop
from npcc.experiments.study._recal import RecalibratedIndependence


def _controls() -> FitControlsRosenblattBicop:
  return FitControlsRosenblattBicop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )


def _sample(n: int, d: int) -> tuple[torch.Tensor, torch.Tensor]:
  """Scores that depend on each other and, column by column, on ``x``."""
  gen = torch.Generator().manual_seed(0)
  x = torch.rand(n, 2, generator=gen, dtype=torch.float64)
  z = torch.randn(n, d, generator=gen, dtype=torch.float64)
  z = z + 0.8 * z[:, [0]] + 1.5 * (x[:, [0]] - 0.5)
  return cast("torch.Tensor", torch.special.ndtr(z / z.std(dim=0))), x


@pytest.mark.usefixtures("register_linear_gaussian_backend")
def test_every_score_is_regressed_on_the_covariates_alone() -> None:
  """Each of the ``d`` scores, the first too, must have a factor on ``x``.

  A chain leaves its first variable uniform; inherited unchanged, the arm
  would model ``d - 1`` scores and read the first as already calibrated.
  A factor that also saw another score would make it a copula, not
  independence on recalibrated margins. So its log density must be the sum,
  over all ``d`` columns, of one regression of that column on ``x`` alone.
  """
  u, x = _sample(200, 3)
  recal = RecalibratedIndependence(3).fit(u, _controls(), x=x)
  assert len(recal.factors_) == 3
  expected = torch.zeros(u.shape[0], dtype=torch.float64)
  for j in range(3):
    alone = recal._new_factor().fit(u[:, j], x=x)
    expected += torch.log(alone.pdf(u[:, j], x=x))
  torch.testing.assert_close(recal.logpdf(u, x=x), expected)
  first = torch.log(recal.factors_[0].pdf(u[:, 0], x=x))
  assert first.abs().max() > 0.1


@pytest.mark.usefixtures("register_linear_gaussian_backend")
def test_its_rosenblatt_transform_is_inverted_column_by_column() -> None:
  """The inverse must read each level off the factor of its own column.

  Read off the chain's order instead, a column would be mapped through
  another variable's factor and a draw would land on the wrong margin.
  """
  u, x = _sample(200, 3)
  recal = RecalibratedIndependence(3).fit(u, _controls(), x=x)
  w = recal.rosenblatt(u, x=x)
  for j, factor in enumerate(recal.factors_):
    torch.testing.assert_close(w[:, j], factor.cdf(u[:, j], x=x))
  torch.testing.assert_close(
    recal.inverse_rosenblatt(w, x=x), u, atol=1e-6, rtol=0.0
  )


def test_it_is_not_fitted_until_every_factor_is() -> None:
  """A member with a chain's ``d - 1`` factors must not pass as fitted."""
  recal = RecalibratedIndependence(3)
  with pytest.raises(RuntimeError, match="must be fitted"):
    recal.logpdf(torch.full((4, 3), 0.5, dtype=torch.float64))
