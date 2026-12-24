"""The averaged vine's mass, estimated from its own sampler's draws.

Hermetic: the pairs follow a fixed law whose two directions disagree
(:class:`tests.conftest.SkewedShiftBackend`), so the averaged vine is far
from normalized, and its mass at ``d = 3`` is known from a grid.
"""

from __future__ import annotations

import math

import pytest
import torch
from pyvinecopulib import RVineStructure

from npcc import RosenblattVinecop
from npcc.experiments.study._mass import importance_row, sampler_mass
from tests.test_vine_directions import fit, gaussian_copula_sample, grid_mass


@pytest.fixture
def members(register_skewed_shift_backend: None) -> list[RosenblattVinecop]:
  u = gaussian_copula_sample(200, 3, 0.6, seed=1)
  return [
    fit(u, RVineStructure.from_order(order), backend="skewed-shift")
    for order in ([1, 2, 3], [2, 3, 1])
  ]


def test_the_sampler_estimates_the_mass_a_grid_integrates(
  members: list[RosenblattVinecop],
) -> None:
  """The estimate must find the mass a grid finds, and its control one.

  A proposal that was not the sampler's density -- a direction taken wrong,
  or draws from another member than the one evaluated -- would bias the
  ratios, and the mass of every vine at d >= 10 would be misread; the
  control, whose mean is one by construction, is what shows it.
  """
  rows = sampler_mass(members, 4000, seed=3)
  by_member = {row["member"]: row for row in rows}
  grid = [grid_mass(member)[0] for member in members]
  for j, mass in enumerate(grid):
    row = by_member[j]
    assert abs(float(row["mass"]) - mass) < 4.0 * float(row["mass_se"])
    assert abs(float(row["control"]) - 1.0) < 4.0 * float(row["control_se"])
  mixture = by_member["mixture"]
  expected = sum(grid) / len(grid)
  assert abs(float(mixture["mass"]) - expected) < 4.0 * float(
    mixture["mass_se"]
  )
  assert abs(float(mixture["control"]) - 1.0) < 4.0 * float(
    mixture["control_se"]
  )
  # The averaged vines are far from normalized, so the test can tell.
  assert abs(expected - 1.0) > 10.0 * float(mixture["mass_se"])
  assert 0.0 < float(mixture["mass_ess_share"]) <= 1.0


def test_importance_row_survives_ratios_past_the_float_range() -> None:
  """A ratio past ``exp(709)`` must not turn the estimate into nan.

  At d = 20 a single draw can carry a log ratio in the hundreds; summing
  the ratios unscaled would overflow and report no mass at all.
  """
  log_ratio = torch.tensor([800.0, 0.0, 0.0, 0.0], dtype=torch.float64)
  row = importance_row(log_ratio)
  assert row["log_mean"] == pytest.approx(800.0 - math.log(4.0))
  assert row["ess_share"] == pytest.approx(0.25)
  with pytest.raises(ValueError, match="one covariate row per draw"):
    sampler_mass(
      [RosenblattVinecop(None, RVineStructure.from_order([1, 2]))],
      3,
      x=torch.zeros(2, 1),
    )
