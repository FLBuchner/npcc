"""The S3 time-series truth: simulation, Hamilton filter, one-step laws."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from scipy import special, stats

from npcc.experiments.dgps import (
  TEST_DAYS,
  TRAIN_DAYS,
  SeasonalRegimeSeries,
  draw_series_dgp,
)


def _gen(seed: int) -> torch.Generator:
  return torch.Generator().manual_seed(seed)


def test_simulation_has_the_stated_shapes_and_defaults() -> None:
  """The runner relies on (T, d) responses and (T, d + 1) covariates."""
  series = draw_series_dgp(3, seed=1)
  y, x = series.simulate(TRAIN_DAYS + TEST_DAYS, _gen(0))
  assert TRAIN_DAYS == 4 * 365 and TEST_DAYS == 365
  assert y.shape == (TRAIN_DAYS + TEST_DAYS, 3)
  assert x.shape == (TRAIN_DAYS + TEST_DAYS, 4)
  assert y.dtype == torch.float64 and x.dtype == torch.float64
  np.testing.assert_allclose(x[:, -1].numpy(), (np.arange(len(x)) / 365.25) % 1)


def test_hamilton_filter_matches_brute_force_over_regime_paths() -> None:
  """The one-step density is exact only if the filter is.

  On six days, ``f(y_t | past)`` is ``L_t / L_{t-1}`` with ``L_t`` the joint
  density of days ``0..t`` summed over all ``2^(t+1)`` regime paths.
  """
  series = draw_series_dgp(3, seed=2, stay=(0.8, 0.7))
  y, x = series.simulate(6, _gen(1))
  law = series.one_step_law(y, x)
  days = np.arange(6)
  v = law.margin_cdf(y).numpy()
  z = special.ndtri(v)
  marg = (stats.norm.logpdf(z) - np.log(law.sd)).sum(axis=1)
  cop = np.column_stack([series.innovation_logpdf(v, days, k) for k in (0, 1)])
  dens = np.exp(cop + marg[:, None])
  joint = []
  for t in range(6):
    total = 0.0
    for path in itertools.product((0, 1), repeat=t + 1):
      prob = series.stationary[path[0]]
      for a, b in itertools.pairwise(path):
        prob *= series.transition[a, b]
      total += prob * np.prod([dens[s, k] for s, k in enumerate(path)])
    joint.append(np.log(total))
  expected = np.diff(np.concatenate([[0.0], joint]))
  np.testing.assert_allclose(
    series.one_step_logpdf(y, x).numpy(), expected, rtol=1e-10
  )


def test_one_step_density_integrates_to_one() -> None:
  """An unnormalized one-step density biases every log-score gap."""
  series = draw_series_dgp(2, seed=3)
  y, x = series.simulate(200, _gen(2))
  law = series.one_step_law(y[:150], x[:151])
  zg = np.linspace(-7, 7, 401)
  dz = zg[1] - zg[0]
  zz = np.stack(np.meshgrid(zg, zg, indexing="ij"), -1).reshape(-1, 2)
  for t in (40, 150):
    pts = torch.from_numpy(law.mean[t] + law.sd[t] * zz)
    dens = law.logpdf(pts, t).exp().numpy()
    mass = dens.sum() * dz * dz * law.sd[t].prod()
    assert mass == pytest.approx(1.0, abs=1e-3)


def test_one_step_sampler_matches_the_one_step_density() -> None:
  """The forecast draws (energy scores) must come from the scored density.

  Rectangle probabilities of 20000 draws at one origin agree with the
  density integrated over the same rectangles.
  """
  series = draw_series_dgp(2, seed=4)
  y, x = series.simulate(120, _gen(3))
  law = series.one_step_law(y[:100], x[:101])
  t = 100
  draws = law.sample(_gen(4), t, 20000).numpy()
  e = (draws - law.mean[t]) / law.sd[t]
  zg = np.linspace(-7, 7, 401)
  dz = zg[1] - zg[0]
  zz = np.stack(np.meshgrid(zg, zg, indexing="ij"), -1).reshape(-1, 2)
  dens = law.logpdf(torch.from_numpy(law.mean[t] + law.sd[t] * zz), t).exp()
  w = dens.numpy() * dz * dz * law.sd[t].prod()
  for c0, c1 in ((-1.0, -1.0), (0.0, 0.0), (1.0, -0.5), (-1.5, 1.0)):
    p_quad = w[(zz[:, 0] < c0) & (zz[:, 1] < c1)].sum()
    p_draw = np.mean((e[:, 0] < c0) & (e[:, 1] < c1))
    se = np.sqrt(p_quad * (1 - p_quad) / len(e))
    assert abs(p_draw - p_quad) < 4 * se + 1e-3


def test_simulated_series_follows_its_one_step_laws() -> None:
  """The simulator and the one-step density must describe one process.

  The one-step PITs of a simulated series are uniform, and one fresh draw
  per day from the one-step laws has the same within-day dependence as the
  series itself.
  """
  series = draw_series_dgp(3, seed=5)
  y, x = series.simulate(TRAIN_DAYS, _gen(5))
  law = series.one_step_law(y, x)
  u = law.margin_cdf(y).numpy()
  for j in range(3):
    assert stats.kstest(u[:, j], "uniform").pvalue > 1e-3
  fresh = law.margin_cdf(law.sample(_gen(6))).numpy()
  for a, b in ((0, 1), (1, 2)):
    tau_obs = stats.kendalltau(u[:, a], u[:, b]).statistic
    tau_new = stats.kendalltau(fresh[:, a], fresh[:, b]).statistic
    assert abs(tau_obs - tau_new) < 0.05


def test_the_forecast_and_the_regime_are_informative() -> None:
  """A truth where X or the regime carried nothing would test nothing.

  The forecast must explain part of each anomaly, the one-step residuals
  must be dependent, and the filtered probability of the strong regime must
  track the simulated regime.
  """
  series = draw_series_dgp(3, seed=6)
  y, x, regime = series._simulate(TRAIN_DAYS, _gen(7))
  days = np.arange(TRAIN_DAYS)
  anomaly = y.numpy() - series.level(days)
  signal = x.numpy()[:, :3] - series.level(days)
  for j in range(3):
    assert np.corrcoef(anomaly[:, j], signal[:, j])[0, 1] > 0.3
  law = series.one_step_law(y, x)
  resid = (y.numpy() - law.mean) / law.sd
  assert np.abs(np.corrcoef(resid.T) - np.eye(3)).max() > 0.1
  strong = law.regime_probs[:, 1]
  assert strong[regime == 1].mean() > strong[regime == 0].mean() + 0.1


def test_the_default_truth_has_copula_signal_in_both_regimes() -> None:
  """A calm regime with almost no dependence leaves no copula to estimate.

  The calm regime holds 70% of days, and at a tree-1 tau of at most 0.24
  there the independence copula scores close to every estimate. Tree 1
  must span 0.2--0.7 in the strong regime and 0.12--0.42 in the calm one,
  with tau decaying by 0.7 per tree.
  """
  series = draw_series_dgp(3, seed=1)
  tbar = series.seasonal_tau(np.linspace(0.0, 365.25, 20001))
  for kappa, (lo, hi) in zip(
    series.strengths, ((0.12, 0.42), (0.2, 0.7)), strict=True
  ):
    assert (kappa * tbar).min() == pytest.approx(lo, abs=1e-6)
    assert (kappa * tbar).max() == pytest.approx(hi, abs=1e-6)
  assert series.stationary[0] == pytest.approx(0.7)
  assert series.tree_decay == pytest.approx(0.7)


def test_series_seeds_reproduce() -> None:
  """A truth that changed between runs of one seed breaks the paired design."""
  a, b = draw_series_dgp(3, seed=7), draw_series_dgp(3, seed=7)
  assert a.to_dict() == b.to_dict()
  ya, xa = a.simulate(50, _gen(8))
  yb, xb = b.simulate(50, _gen(8))
  torch.testing.assert_close(ya, yb, rtol=0.0, atol=0.0)
  torch.testing.assert_close(xa, xb, rtol=0.0, atol=0.0)
  assert draw_series_dgp(3, seed=8).to_dict() != a.to_dict()


def test_one_step_law_refuses_misaligned_covariates() -> None:
  """x must cover the observed days, plus at most the day being forecast."""
  series = draw_series_dgp(2, seed=9)
  y, x = series.simulate(20, _gen(9))
  with pytest.raises(ValueError, match="x must have shape"):
    series.one_step_law(y[:10], x[:15])
  assert isinstance(series, SeasonalRegimeSeries)


def test_the_copula_given_covariates_mixes_with_the_stationary_law() -> None:
  """Given the covariates alone, every day mixes the regimes at ``(0.7, 0.3)``.

  The regime is independent of the covariates and starts stationary, so the
  copula of the true PITs given ``x_t`` weights the regimes by the
  stationary law on every day. Keeping the filtered probabilities would
  give the copula given the past again, and the truth arm would score zero;
  other weights would move it. The margins must not change.
  """
  series = draw_series_dgp(3, seed=5)
  y, x = series.simulate(200, _gen(5))
  law = series.one_step_law(y, x)
  given = law.copula_given_covariates()
  np.testing.assert_allclose(series.stationary, [0.7, 0.3])
  np.testing.assert_allclose(given.regime_probs, np.tile([0.7, 0.3], (200, 1)))
  np.testing.assert_array_equal(given.mean, law.mean)
  np.testing.assert_array_equal(given.sd, law.sd)
  u = law.margin_cdf(y)
  rows = np.arange(150, 200)
  days = np.arange(200)[rows]
  comp = np.column_stack(
    [
      series.innovation_logpdf(u.numpy()[rows], days, k) + np.log(p)
      for k, p in enumerate((0.7, 0.3))
    ]
  )
  np.testing.assert_allclose(
    given.copula_logpdf(u[rows], t=rows).numpy(),
    special.logsumexp(comp, axis=1),
  )


def test_each_point_is_evaluated_at_its_own_day() -> None:
  """A day per point must evaluate point ``i`` under day ``t[i]``'s law.

  The truth arm evaluates the test days alone; a point read at another
  day's phase or regime probabilities would score the wrong copula, and a
  day array of the wrong length must be refused, not broadcast.
  """
  series = draw_series_dgp(2, seed=6)
  y, x = series.simulate(120, _gen(6))
  law = series.one_step_law(y, x)
  u = law.margin_cdf(y)
  rows = np.array([100, 7, 55])
  each = torch.cat([law.copula_logpdf(u[[t]], t=int(t)) for t in rows])
  torch.testing.assert_close(law.copula_logpdf(u[rows], t=rows), each)
  torch.testing.assert_close(
    law.margin_cdf(y[rows], t=rows), law.margin_cdf(y)[rows]
  )
  with pytest.raises(ValueError, match="one day per point"):
    law.copula_logpdf(u[rows], t=rows[:2])


def test_the_past_holds_information_beyond_the_covariates() -> None:
  """The one-step copula must beat the copula given the covariates on average.

  The expected log ratio of the copula given the past to the copula given
  the covariates alone is the information the past holds about the true
  PITs; with a persistent regime it is clearly positive. A filter that
  ignored the past, or a sign error in the truth arm, would show zero or
  less.
  """
  series = draw_series_dgp(5, seed=7)
  y, x = series.simulate(1000, _gen(7))
  law = series.one_step_law(y, x)
  u = law.margin_cdf(y).clamp(1e-10, 1.0 - 1e-10)
  gap = law.copula_logpdf(u) - law.copula_given_covariates().copula_logpdf(u)
  tail = gap[200:].numpy()
  assert tail.mean() > 3.0 * tail.std(ddof=1) / np.sqrt(len(tail))
