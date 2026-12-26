"""Every study's truth is a normalized copula density, at the studies' own d.

The grid checks in ``test_dgps.py`` stop at d = 3. Here the mass of the true
copula is estimated by importance sampling at d = 5, on the truths the study
configurations draw: half the points come from the copula ``c`` and half
are uniform, so together they follow ``m = (c + 1) / 2``, and the mean of
``c / m`` estimates the integral of ``c``. The ratio is bounded by 2, so the
estimate's error is small and well estimated at a few thousand points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from npcc.experiments.dgps import SeasonalRegimeSeries
from npcc.experiments.study.config import Cell, load_study
from npcc.experiments.study.runner import DGPS, cell_seeds

CONFIGS = Path(__file__).parents[2] / "configs"
#: Draws from ``c``, and as many uniform ones.
M = 20_000
D = 5
BASE_SEED = 317


def _cell(name: str, kind: str) -> tuple[Cell, int]:
  """The first replicate's cell of ``kind`` at d = 5 and its truth seed."""
  config = load_study(CONFIGS / name)
  first = config.cells()[0].rep
  cell = next(
    c for c in config.cells([first]) if c.dgp.kind == kind and c.d == D
  )
  return cell, cell_seeds(cell, config, BASE_SEED)["truth"]


def _ratio(log_c: torch.Tensor) -> np.ndarray:
  """``c / m`` with ``m = (c + 1) / 2``, from ``log c``."""
  return 2.0 / (1.0 + np.exp(-log_c.numpy()))


def _assert_unit_mass(from_c: np.ndarray, from_uniform: np.ndarray) -> None:
  mass = (from_c.mean() + from_uniform.mean()) / 2.0
  se = np.sqrt((from_c.var() + from_uniform.var()) / len(from_c)) / 2.0
  assert abs(mass - 1.0) < 4.0 * se, f"mass {mass:.5f} +- {se:.5f}"


@pytest.mark.parametrize(
  ("config", "kind"),
  [
    (config, kind)
    for config in ("study_s1.toml", "study_s2.toml")
    for kind in ("mixture", "vine", "nsvine")
  ],
)
def test_the_conditional_truths_integrate_to_one(
  config: str, kind: str
) -> None:
  """A truth whose copula density is not normalized biases every copula KL
  by its log mass, in the same direction for every arm; the d = 3 grid
  checks cannot see a defect that appears only in trees >= 3."""
  cell, seed = _cell(config, kind)
  params = cell.dgp.params_for(cell.setting)
  truth = DGPS.draw_dgp(kind, D, seed=seed, **params)
  gen = torch.Generator().manual_seed(seed)
  x = truth.sample_x(M, gen)
  u = truth.margin_cdf(truth.sample(x, gen), x)
  from_c = _ratio(truth.copula_logpdf(u, x))
  x = truth.sample_x(M, gen)
  uniform = torch.rand((M, D), generator=gen, dtype=torch.float64)
  _assert_unit_mass(from_c, _ratio(truth.copula_logpdf(uniform, x)))


@pytest.mark.parametrize("day", [100, 300])
def test_the_seasonal_one_step_law_integrates_to_one(day: int) -> None:
  """S3 scores the copula of each day's one-step law, a mixture over the
  regimes of seasonal vines; a law that lost a regime weight or a tree
  would not integrate to one, and every S3 copula KL would move by it."""
  cell, seed = _cell("study_s3.toml", "seasonal")
  params = cell.dgp.params_for(cell.setting)
  series = DGPS.draw_series("seasonal", D, seed=seed, **params)
  assert isinstance(series, SeasonalRegimeSeries)
  gen = torch.Generator().manual_seed(seed)
  y, x = series.simulate(400, gen)
  law = series.one_step_law(y, x)
  u = law.margin_cdf(law.sample(gen, t=day, n=M), t=day)
  from_c = _ratio(law.copula_logpdf(u, t=day))
  uniform = torch.rand((M, D), generator=gen, dtype=torch.float64)
  _assert_unit_mass(from_c, _ratio(law.copula_logpdf(uniform, t=day)))
