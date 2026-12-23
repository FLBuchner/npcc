"""Model A2: one-step weather forecasts through the core decompositions.

Each station is one daily series, fitted once. Every regression is a one-step
forecaster -- the three margins, every chain factor, every pair direction --
and every value at a fitted row is prequential: read off the forecast issued
from the rows before it, on the verification clock. So a single fit of the
whole series yields the test period's log densities
(:meth:`~npcc.RosenblattMixture.fitted_logpdf`), and draws at every test
issue come from the same forecasts under :func:`~npcc.forecast_at`.

The copula arms share the margins. The chain-rule and vine mixtures hold
``k`` members each; their first members, the chain along the first drawn
order and the vine on the structure Dissmann's algorithm selects, are arms of
their own. Structures are selected on the training rows verified before the
first test issue, as is the Gaussian reference's correlation, so nothing is
chosen with the test period in view.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
  forecast_at,
  select_structure,
  weighted_random_structure,
)
from npcc.experiments.application.config import ResponseSpec
from npcc.experiments.application.copulas import (
  _gaussian_correlation,
  _normal_scores,
)
from npcc.experiments.application.derived import derive
from npcc.experiments.application.joint_scores import inverse_margins
from npcc.experiments.application.rolling_scores import (
  DERIVED,
  MODELED,
  score_case,
)
from npcc.experiments.application.scores import crps_from_quantiles

if TYPE_CHECKING:
  from collections.abc import Iterator
  from pathlib import Path

  from npcc.experiments.application.rolling_data import DailySeries

_GRID = QuantileTableConfig(smoothing=0, min_slope=0.01)
_LEVELS = np.arange(1, 200) / 200
_SPECS = (
  ResponseSpec("identity"),
  ResponseSpec("logit", scale=100, boundary_nudge=0.05),
  ResponseSpec("identity"),
)
_EPS = 1e-6
#: The number of modeled variables, the width of every array below.
_D = len(MODELED)
#: The copula arms, the vine mixture first: it is the paired reference.
ARMS = (
  "vine-mixture",
  "vine",
  "chain-mixture",
  "chain",
  "gaussian",
  "independence",
)


@contextmanager
def _timed(timing: dict[str, float], name: str) -> Iterator[None]:
  start = time.perf_counter()
  yield
  timing[name] = timing.get(name, 0.0) + time.perf_counter() - start


def _torch(values: np.ndarray, device: str) -> torch.Tensor:
  return torch.as_tensor(values, dtype=torch.float64, device=device)


@torch.inference_mode()
def fit_margins(series: DailySeries, out: Path) -> None:
  """Fit the three margins once and read the test period off them.

  Parameters
  ----------
  series : DailySeries
      One station on the verification clock.
  out : pathlib.Path
      Temporary station margin directory.
  """
  cfg = series.cfg
  timing: dict[str, float] = {}
  x = _torch(series.features(), cfg.device)
  tests = np.flatnonzero(series.test)
  n = len(series.issue)
  pits = np.full((n, _D), np.nan)
  logpdf = np.full_like(pits, np.nan)
  quantiles = np.full((n, len(_LEVELS), _D), np.nan)
  rows = torch.as_tensor(tests).repeat_interleave(len(_LEVELS))
  grid = _torch(np.tile(_LEVELS, len(tests)), cfg.device)
  for j, (name, spec) in enumerate(zip(MODELED, _SPECS, strict=True)):
    margin = create_backend(
      cfg.backend,
      transform=spec.transform,
      quantile_table_config=_GRID,
      eps=_EPS,
      device=cfg.device,
      batch_size=cfg.batch_size,
      backend_kwargs=cfg.backend_kwargs(cfg.model_path, _D),
    )
    y = _torch(spec.to_model(series.y[:, j], name), cfg.device)
    with _timed(timing, f"margin_{name}_s"):
      margin.fit(y, x=x)
      pits[:, j] = to_numpy(margin.fitted_cdf())
      logpdf[:, j] = to_numpy(margin.fitted_logpdf()) - spec.log_scale
      with forecast_at(rows):
        q = margin.icdf(grid, x=x[rows])
    quantiles[tests, :, j] = to_numpy(q).reshape(len(tests), -1) * spec.scale
  save_margins(series, out, pits, logpdf, quantiles)
  (out / "timing.json").write_text(json.dumps(timing))


def save_margins(
  series: DailySeries,
  out: Path,
  pits: np.ndarray,
  logpdf: np.ndarray,
  quantiles: np.ndarray,
) -> None:
  """Store the prequential PITs and score the test forecasts.

  Parameters
  ----------
  series : DailySeries
      Station measurements and verification dates.
  out : pathlib.Path
      Margin stage directory.
  pits, logpdf : numpy.ndarray
      Marginal PITs and log densities by row and variable, in the
      variables' own units.
  quantiles : numpy.ndarray
      Test quantiles by row, probability and variable.
  """
  test = series.test
  if (
    not np.isfinite(pits[test]).all()
    or not np.isfinite(logpdf[test]).all()
    or not np.isfinite(quantiles[test]).all()
  ):
    raise ValueError(
      "Test PITs, log densities and quantiles must be finite; check the "
      "warm-up with the preflight stage"
    )
  rows = []
  for j, name in enumerate(MODELED):
    scores = crps_from_quantiles(
      series.y[test, j], quantiles[test, :, j], _LEVELS
    )
    for i, score in zip(np.flatnonzero(test), scores, strict=True):
      rows.append(
        {
          "station": series.station,
          "issue": series.issue[i],
          "variable": name,
          "pit": pits[i, j],
          "logpdf": logpdf[i, j],
          "crps": score,
        }
      )
  np.savez(
    out / "predictions.npz",
    issue=series.issue,
    pits=pits,
    logpdf=logpdf,
    quantiles=quantiles,
    levels=_LEVELS,
  )
  pd.DataFrame(rows).to_parquet(out / "margins.parquet", index=False)


def copula_controls(series: DailySeries) -> FitControlsRosenblattBicop:
  """The settings every chain factor and pair direction is built from.

  Parameters
  ----------
  series : DailySeries
      The station, whose configuration names the backend and its windows.

  Returns
  -------
  FitControlsRosenblattBicop
      One-step forecasters on the logit of the conditioning scores, without
      a Sinkhorn projection, which a prequential density cannot carry.
  """
  cfg = series.cfg
  return FitControlsRosenblattBicop(
    backend=cfg.dependence,
    backend_kwargs=cfg.backend_kwargs(cfg.dependence_path, _D),
    device=cfg.device,
    batch_size=cfg.batch_size,
    feature_transform="logit",
    quantile_table_config=_GRID,
    sinkhorn_iters=None,
  )


def copula_data(pits: np.ndarray) -> np.ndarray:
  """The copula's data: the PITs, a gap in every column where one is missing.

  Parameters
  ----------
  pits : numpy.ndarray, shape (T, d)
      Prequential marginal PITs, NaN where a margin has none.

  Returns
  -------
  numpy.ndarray, shape (T, d)
      The PITs, kept inside the unit interval, with incomplete rows all NaN.
  """
  u = np.clip(pits, 1e-10, 1 - 1e-10)
  u[~np.isfinite(pits).all(1)] = np.nan
  return u


def fit_mixtures(
  series: DailySeries, u: np.ndarray, timing: dict[str, float]
) -> dict[str, RosenblattMixture]:
  """Fit both mixtures on the whole series, once.

  Parameters
  ----------
  series : DailySeries
      The station.
  u : numpy.ndarray, shape (T, d)
      The copula data, from :func:`copula_data`.
  timing : dict
      Seconds per step, updated in place.

  Returns
  -------
  dict
      The chain-rule mixture under ``"chain-mixture"`` and the vine mixture
      under ``"vine-mixture"``.
  """
  cfg = series.cfg
  controls = copula_controls(series)
  data = _torch(u, cfg.device)
  x = _torch(series.features(), cfg.device)
  train = data[torch.as_tensor(series.training_rows())]
  with _timed(timing, "structures_s"):
    structures = [select_structure(train)] + [
      weighted_random_structure(train, cfg.base_seed + j)
      for j in range(1, cfg.k)
    ]
  vines = [RosenblattVinecop(None, s, device=cfg.device) for s in structures]
  mixtures = {
    "chain-mixture": RosenblattMixture(
      d=_D,
      decomposition="chain",
      k=cfg.k,
      seed=cfg.base_seed,
      device=cfg.device,
    ),
    "vine-mixture": RosenblattMixture(vines),
  }
  for name, mixture in mixtures.items():
    with _timed(timing, f"fit_{name}_s"):
      mixture.fit(data, controls, x=x)
      mixture.fitted_logpdf()
  return mixtures


@torch.inference_mode()
def fit_copulas(series: DailySeries, margins: Path, out: Path) -> None:
  """Fit every copula arm once, then score the test period.

  Parameters
  ----------
  series : DailySeries
      One station on the verification clock.
  margins : pathlib.Path
      Completed margin stage.
  out : pathlib.Path
      Temporary station copula directory.
  """
  with np.load(margins / "predictions.npz") as data:
    if not np.array_equal(data["issue"], series.issue):
      raise ValueError("Margin issues must match the selected station")
    pits, logpdf, q = data["pits"], data["logpdf"], data["quantiles"]
  timing: dict[str, float] = {}
  u = copula_data(pits)
  mixtures = fit_mixtures(series, u, timing)
  tests = np.flatnonzero(series.test)
  logs, members = {}, {}
  for name, mixture in mixtures.items():
    member = torch.stack([m.fitted_logpdf() for m in mixture.members])
    members[name] = to_numpy(member)
    logs[name] = to_numpy(mixture.fitted_logpdf())
    logs[name.removesuffix("-mixture")] = members[name][0]
  for name, values in logs.items():
    if not np.isfinite(values[tests]).all():
      raise ValueError(
        f"The {name} copula must have a finite density at every test issue; "
        "check the warm-up with the preflight stage"
      )
  np.savez(
    out / "logs.npz",
    issue=series.issue,
    **logs,
    **{f"{k}_members": v for k, v in members.items()},
  )
  sims = simulate(series, u, mixtures, timing)
  score_forecasts(series, out, u, logpdf, q, logs, sims)
  (out / "timing.json").write_text(json.dumps(timing))


def simulate(
  series: DailySeries,
  u: np.ndarray,
  mixtures: dict[str, RosenblattMixture],
  timing: dict[str, float],
) -> dict[str, np.ndarray]:
  """Draw ``n_draws`` copula scenarios at every test issue, for every arm.

  Each fitted arm draws inside :func:`~npcc.forecast_at`, so a test issue's
  draws come from its own one-step forecast. The Gaussian reference's
  correlation is fitted on the training rows verified before the first test
  issue.

  Parameters
  ----------
  series : DailySeries
      The station.
  u : numpy.ndarray, shape (T, d)
      The copula data.
  mixtures : dict
      The fitted mixtures, from :func:`fit_mixtures`.
  timing : dict
      Seconds per step, updated in place.

  Returns
  -------
  dict
      Draws of shape ``(n_test, n_draws, d)`` per arm.
  """
  cfg = series.cfg
  tests = np.flatnonzero(series.test)
  m = cfg.n_draws
  x = _torch(series.features(), cfg.device)
  seed = [cfg.base_seed, series.station]
  rng = np.random.default_rng(seed)
  base = rng.uniform(1e-12, 1 - 1e-12, (len(tests), m, _D))
  reference = u[series.training_rows() & np.isfinite(u).all(1)]
  if len(reference) < 2:
    raise ValueError("A2 requires verified training PITs for the Gaussian arm")
  corr = _gaussian_correlation("gaussian", reference)
  normal = _normal_scores(base) @ np.linalg.cholesky(corr).T
  out = {
    "independence": base,
    "gaussian": to_numpy(torch.special.ndtr(torch.from_numpy(normal))),
  }
  fitted = {
    **mixtures,
    "chain": mixtures["chain-mixture"].members[0],
    "vine": mixtures["vine-mixture"].members[0],
  }
  # A block of issues per call keeps the cascade's tables bounded.
  block = max(1, 4096 // m)
  for name, copula in fitted.items():
    draws = np.empty((len(tests), m, _D))
    with _timed(timing, f"sample_{name}_s"):
      for start in range(0, len(tests), block):
        issues = tests[start : start + block]
        rows = torch.as_tensor(issues).repeat_interleave(m)
        with forecast_at(rows):
          sample = copula.sample(len(rows), x=x[rows], seeds=[*seed, start])
        draws[start : start + len(issues)] = to_numpy(sample).reshape(
          len(issues), m, _D
        )
    out[name] = draws
  return out


def score_forecasts(
  series: DailySeries,
  out: Path,
  u: np.ndarray,
  logpdf: np.ndarray,
  q: np.ndarray,
  logs: dict[str, np.ndarray],
  sims: dict[str, np.ndarray],
) -> None:
  """Score every arm at every test issue, and keep the draws if asked.

  Parameters
  ----------
  series : DailySeries
      The station.
  out : pathlib.Path
      Copula stage directory.
  u : numpy.ndarray, shape (T, d)
      The copula data.
  logpdf : numpy.ndarray, shape (T, d)
      The margins' prequential log densities, in the variables' units.
  q : numpy.ndarray, shape (T, L, d)
      The margins' test quantiles.
  logs : dict
      Each fitted arm's prequential copula log density, by row.
  sims : dict
      Each arm's copula draws, from :func:`simulate`.
  """
  cfg = series.cfg
  tests = np.flatnonzero(series.test)
  train = series.training_rows()
  scale = np.nanstd(series.y[train], axis=0)
  z = _normal_scores(u)
  reference = u[train & np.isfinite(u).all(1)]
  corr = _gaussian_correlation("gaussian", reference)
  log_gaussian = -0.5 * (
    np.linalg.slogdet(corr)[1]
    + np.einsum("ij,jk,ik->i", z, np.linalg.inv(corr) - np.eye(_D), z)
  )
  arm_logs = {
    **logs,
    "gaussian": log_gaussian,
    "independence": np.zeros(len(u)),
  }
  rows = []
  samples: dict[str, list[np.ndarray]] = {}
  for k, i in enumerate(tests):
    for arm in ARMS:
      sim = sims[arm][k]
      if not ((sim >= 0) & (sim <= 1)).all():
        raise ValueError(
          f"Invalid simulated PITs at {series.issue[i]} for {arm}"
        )
      measured = inverse_margins(sim[None], _LEVELS, q[i : i + 1])[0]
      draws = np.column_stack([measured, derive(measured, MODELED, DERIVED)])
      rows.append(
        score_case(
          series.station,
          series.issue[i],
          arm,
          series.y[i],
          draws,
          scale,
          -arm_logs[arm][i] - logpdf[i].sum(),
        )
      )
      if cfg.save_draws:
        samples.setdefault(arm, []).append(draws.astype(np.float32))
  if samples:
    np.savez(
      out / "draws.npz",
      allow_pickle=False,
      issue=series.issue[tests],
      variables=MODELED + DERIVED,
      **{k: np.stack(v) for k, v in samples.items()},
    )
  pd.DataFrame(rows).to_parquet(out / "scores.parquet", index=False)
