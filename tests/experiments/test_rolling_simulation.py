"""Compare the two batched inversions to the fitted vine cascade."""

from __future__ import annotations

import numpy as np
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import FitControlsRosenblattBicop, fit_rolling_vines
from npcc.experiments.application._rolling_simulation import simulate


def test_batched_inversions(register_linear_gaussian_backend: None) -> None:
  """Swapped leaves, roots or dates must change the reference draws."""
  rng = np.random.default_rng(42)
  base = rng.uniform(size=(3, 7, 3))
  base[0, 0] = [1e-12, 1.0 - 1e-12, 0.3]
  controls = FitControlsRosenblattBicop(
    backend="linear-gaussian", feature_transform="logit"
  )
  weather = torch.from_numpy(rng.normal(size=(len(base), 2)))
  forecasts = []
  expected = []
  for date, uniforms in enumerate(base):
    fit = fit_rolling_vines(
      torch.from_numpy(rng.uniform(size=(60, 3))),
      controls,
      x=torch.from_numpy(rng.normal(size=(60, 2))),
      conditional_history=torch.from_numpy(rng.uniform(size=(60, 3, 2))),
    )
    forecasts.append(fit)
    expected.append(
      [
        to_numpy(
          vine.inverse_rosenblatt(
            torch.from_numpy(uniforms),
            x=weather[date].expand(len(uniforms), -1),
          )
        )
        for vine in fit.vines
      ]
    )
  sizes = []

  def predict(
    directions: np.ndarray,
    days: np.ndarray,
    given: np.ndarray,
    probabilities: np.ndarray,
    roots: np.ndarray | None,
  ) -> np.ndarray:
    sizes.append(len(days))
    values = np.empty_like(probabilities)
    keys = np.column_stack((days, directions))
    for key in np.unique(keys, axis=0):
      mask = (keys == key).all(axis=1)
      date, target, conditioning, *extra = key
      x = weather[date].expand(int(mask.sum()), -1)
      if roots is None:
        leaves = [j for j in range(3) if j != conditioning]
        pair = (
          forecasts[date]
          .vines[conditioning]
          .get_pair_copula(0, leaves.index(target))
        )
      else:
        (root,) = extra
        assert [target, conditioning] == [j for j in range(3) if j != root]
        pair = forecasts[date].vines[root].get_pair_copula(1, 0)
        x = torch.column_stack((torch.from_numpy(roots[mask]), x))
      uv = torch.from_numpy(np.column_stack((probabilities[mask], given[mask])))
      values[mask] = to_numpy(pair.hinv2(uv, x=x))
    return values

  np.testing.assert_allclose(
    simulate(base, predict), expected, atol=1e-12, rtol=0
  )
  assert sizes == [base.size, 2 * base.size]
