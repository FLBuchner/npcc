"""Chronological Model A2 forecasts with separate marginal and dependence models."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  create_backend,
)
from npcc.experiments.application._rolling_batches import (
  Histories,
  Tree,
  chunks,
)
from npcc.experiments.application._rolling_simulation import simulate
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
from npcc.experiments.vine_runner import mixture_log_density

if TYPE_CHECKING:
  from collections.abc import Callable

  from npcc.experiments.application.rolling_data import (
    DailyCases,
    RollingConfig,
  )

_GRID = QuantileTableConfig(smoothing=0, min_slope=0.01)
_LEVELS = np.arange(1, 200) / 200
_SPECS = (
  ResponseSpec("identity"),
  ResponseSpec("logit", scale=100, boundary_nudge=0.05),
  ResponseSpec("identity"),
)
_ROOTS = ("root_T", "root_RH", "root_P")
_EPS = 1e-6


def _kwargs(cfg: RollingConfig, n: int) -> dict[str, object]:
  return {
    "model_path": str(cfg.model_path),
    "context_length": cfg.context_length,
    "history_columns": n,
  }


def _interior(p: torch.Tensor) -> np.ndarray:
  if not ((p > 0) & (p < 1)).all():
    raise ValueError("Rolling forecasts must give finite PITs inside (0, 1)")
  return to_numpy(p.clamp(_EPS, 1 - _EPS))


@torch.inference_mode()
def fit_margins(cases: DailyCases, out: Path) -> None:
  """Forecast each margin using verified history and issue-time predictors.

  Parameters
  ----------
  cases : DailyCases
      One station on the verification clock.
  out : pathlib.Path
      Temporary station margin directory.
  """
  cfg = cases.cfg
  if cfg.backend in ("emos", "tabpfn"):
    from npcc.experiments.application import _rolling_tabular

    _rolling_tabular.fit_margins(cases, out)
    return
  n = len(cases.issue)
  pits = np.full((n, 3), np.nan)
  logpdf = np.full_like(pits, np.nan)
  quantiles = np.full((n, len(_LEVELS), 3), np.nan)
  models = [
    create_backend(
      cfg.backend,
      transform=spec.transform,
      quantile_table_config=_GRID,
      eps=_EPS,
      device=cfg.device,
      batch_size=cfg.batch_size,
      backend_kwargs=_kwargs(cfg, 2),
    )
    for spec in _SPECS
  ]
  y = torch.stack(
    [
      model._prep(spec.to_model(cases.y[:, j], MODELED[j]))
      for j, (model, spec) in enumerate(zip(models, _SPECS, strict=True))
    ],
    dim=1,
  )
  z = torch.stack(
    [model._transform_y(y[:, j]) for j, model in enumerate(models)], dim=1
  )
  x = np.stack(
    [
      np.column_stack([cases.x, np.delete(cases.y[:, :3], j, axis=1)])
      for j in range(3)
    ],
    axis=1,
  )
  histories = Histories(cases, z, models[0]._prep(x))
  query = models[0]._prep(np.column_stack([cases.x, np.zeros((n, 2))]))
  levels = models[0]._native_levels(query)
  grid = query.new_tensor(_LEVELS)
  eligible = cases.eligible(cases.y[:, :3])
  if not eligible[cases.test].all():
    raise ValueError("Insufficient margin history for test issues")
  for dates, slots in histories.batches(np.flatnonzero(eligible)):
    offsets, tasks = np.indices((len(dates), 3)).reshape(2, -1)
    days = dates[offsets]
    # The checkpoint sees transformed targets. Restore each response's
    # scale only after the joint prediction call.
    for rows, predicted in histories.predict(
      models[0], slots, offsets, tasks, query[days]
    ):
      for j, (model, spec) in enumerate(zip(models, _SPECS, strict=True)):
        which = np.flatnonzero(tasks[rows] == j)
        if not len(which):
          continue
        indices = days[rows[which]]
        table = model._reconstruct(predicted[which], levels)
        obs = y[indices, j : j + 1]
        pits[indices, j] = _interior(table.cdf(obs)).ravel()
        test = cases.test[indices]
        if test.any():
          logpdf[indices[test], j] = (
            to_numpy(table.pdf(obs).log()).ravel()[test] - spec.log_scale
          )
          q = table.icdf(grid.expand(len(indices), -1))
          quantiles[indices[test], :, j] = to_numpy(q)[test] * spec.scale
  save_margins(cases, out, pits, logpdf, quantiles)


def save_margins(
  cases: DailyCases,
  out: Path,
  pits: np.ndarray,
  logpdf: np.ndarray,
  quantiles: np.ndarray,
) -> None:
  """Store chronological PITs and score test forecasts in observation units.

  Parameters
  ----------
  cases : DailyCases
      Station measurements and verification dates.
  out : pathlib.Path
      Margin stage directory.
  pits, logpdf : numpy.ndarray
      Marginal ranks and log densities by date and variable.
  quantiles : numpy.ndarray
      Test quantiles by date, probability and variable.
  """
  rows = []
  for j, name in enumerate(MODELED):
    scores = crps_from_quantiles(
      cases.y[cases.test, j], quantiles[cases.test, :, j], _LEVELS
    )
    for i, score in zip(np.flatnonzero(cases.test), scores, strict=True):
      rows.append(
        {
          "station": cases.station,
          "issue": cases.issue[i],
          "variable": name,
          "pit": pits[i, j],
          "logpdf": logpdf[i, j],
          "crps": score,
        }
      )
  if (
    not np.isfinite(logpdf[cases.test]).all()
    or not np.isfinite(quantiles[cases.test]).all()
  ):
    raise ValueError("Test log densities and quantiles must be finite")
  np.savez(
    out / "predictions.npz",
    issue=cases.issue,
    pits=pits,
    logpdf=logpdf,
    quantiles=quantiles,
    levels=_LEVELS,
  )
  pd.DataFrame(rows).to_parquet(out / "margins.parquet", index=False)


def _uniforms(cases: DailyCases, i: int) -> tuple[np.ndarray, list[np.ndarray]]:
  cfg = cases.cfg
  day = int(cases.issue[i].astype("datetime64[D]").astype(int))
  rng = np.random.default_rng([cfg.base_seed, cases.station, day])
  base = rng.uniform(1e-12, 1 - 1e-12, (cfg.n_draws, 3))
  return base, np.array_split(rng.permutation(len(base)), 3)


def _simulate_dates(
  first: Tree, second: Tree, dates: np.ndarray, base: np.ndarray
) -> np.ndarray:
  def predict(
    directions: np.ndarray,
    offsets: np.ndarray,
    given: np.ndarray,
    levels: np.ndarray,
    roots: np.ndarray | None,
  ) -> np.ndarray:
    tree = first if roots is None else second
    return tree.inverse(dates[offsets], directions, given, levels, roots)

  return simulate(base, predict)


def _forecasts(
  base: np.ndarray,
  groups: list[np.ndarray],
  sims: np.ndarray,
  logs: torch.Tensor,
  u: np.ndarray,
  corr: np.ndarray,
) -> dict[str, tuple[float, np.ndarray]]:
  z = _normal_scores(u)
  log_gaussian = -0.5 * (
    np.linalg.slogdet(corr)[1] + z @ (np.linalg.inv(corr) - np.eye(3)) @ z
  )
  normal = _normal_scores(base) @ np.linalg.cholesky(corr).T
  result = {
    "independence": (0.0, base),
    "gaussian": (
      float(log_gaussian),
      to_numpy(torch.special.ndtr(torch.from_numpy(normal))),
    ),
  }
  mixture = np.empty_like(base)
  for root, sim, log, group in zip(_ROOTS, sims, logs, groups, strict=True):
    result[root] = (log.item(), sim)
    mixture[group] = sim[group]
  result["mixture"] = (mixture_log_density(logs).item(), mixture)
  return result


def rolling_pair(cfg: RollingConfig) -> RosenblattBicop:
  """Build the directional predictors for a single dependence model.

  Parameters
  ----------
  cfg : RollingConfig
      Checkpoint, batch size and device for both trees.

  Returns
  -------
  RosenblattBicop
      Pair with the same feature transformation across model families.
  """
  if cfg.dependence == "tabpfn":
    from npcc.experiments.application._rolling_tabular import tabpfn_kwargs

    backend = "tabpfn-quantiles"
    kwargs = tabpfn_kwargs(cfg.dependence_path, cfg.base_seed)
    grid = QuantileTableConfig()
  else:
    backend = cfg.dependence
    kwargs = _kwargs(cfg, 6)
    kwargs["model_path"] = str(cfg.dependence_path)
    grid = _GRID
  return RosenblattBicop(
    FitControlsRosenblattBicop(
      backend=backend,
      backend_kwargs=kwargs,
      device=cfg.device,
      batch_size=cfg.batch_size,
      feature_transform="logit",
      quantile_table_config=grid,
      sinkhorn_iters=None,
    )
  )


def _replay(
  cases: DailyCases,
  pits: np.ndarray,
  after_first: Callable[[], None] | None = None,
) -> tuple[Tree, Tree, np.ndarray, torch.Tensor]:
  """Reuse the verified ranks and root densities across draw counts."""
  pair = rolling_pair(cases.cfg)
  first = Tree(cases, pair, pits)
  eligible = np.isfinite(pits).all(1) & cases.eligible(pits)
  if not eligible[cases.test].all():
    raise ValueError("Insufficient verified PIT history for test issues")
  ranks, lower = first.replay(np.flatnonzero(eligible))
  if after_first is not None:
    after_first()
  if not cases.eligible(ranks)[cases.test].all():
    raise ValueError("Insufficient verified conditional PITs for test issues")
  second = Tree(cases, pair, pits, ranks)
  tests = np.flatnonzero(cases.test)
  _, upper = second.replay(tests)
  logs = lower.log().sum(dim=2) + upper[:, :, 0].log()
  return first, second, ranks, logs


@torch.inference_mode()
def fit_copulas(cases: DailyCases, margins: Path, out: Path) -> None:
  """Replay verified conditional PITs, simulate the mixture and score all arms.

  Parameters
  ----------
  cases : DailyCases
      One station on the verification clock.
  margins : pathlib.Path
      Completed marginal forecasts.
  out : pathlib.Path
      Temporary station copula directory.
  """
  with np.load(margins / "predictions.npz") as data:
    if not np.array_equal(data["issue"], cases.issue):
      raise ValueError("Margin issues must match the selected station")
    pits, logpdf, q = data["pits"], data["logpdf"], data["quantiles"]
  first, second, ranks, logs = _replay(cases, pits)
  np.save(out / "ranks.npy", ranks)
  _score_forecasts(cases, out, pits, logpdf, q, logs, first, second)


def _score_forecasts(
  cases: DailyCases,
  out: Path,
  pits: np.ndarray,
  logpdf: np.ndarray,
  q: np.ndarray,
  logs: torch.Tensor,
  first: Tree,
  second: Tree,
  *,
  simulations: np.ndarray | None = None,
) -> None:
  """Score the same simulated uniforms at nested benchmark sample sizes."""
  cfg = cases.cfg
  tests = np.flatnonzero(cases.test)
  cutoff = cases.issue[cases.test][0] - np.timedelta64(
    cfg.reporting_lag_hours, "h"
  )
  train = (~cases.test) & (cases.valid <= cutoff)
  scale = cases.y[train].std(axis=0)
  reference = pits[train & np.isfinite(pits).all(1)]
  if len(reference) < 2:
    raise ValueError(
      "A2 requires verified training PITs for the Gaussian reference"
    )
  corr = _gaussian_correlation("gaussian", reference)
  rows = []
  samples: dict[str, list[np.ndarray]] = {}
  # Limit the draws held between the two inversion passes. One date
  # alone can already fill a model batch with independent scenarios.
  block = max(1, cfg.batch_size // cfg.n_draws)
  for dates in chunks(tests, block):
    uniforms = [_uniforms(cases, i) for i in dates]
    base = np.stack([u for u, _ in uniforms])

    if simulations is None:
      batch = _simulate_dates(first, second, dates, base)
    else:
      batch = simulations[tests.searchsorted(dates)]
    for i, (draw, groups), sims in zip(dates, uniforms, batch, strict=True):
      issue = cases.issue[i]
      for arm, (logcop, sim) in _forecasts(
        draw, groups, sims, logs[i], pits[i], corr
      ).items():
        if not ((sim >= 0) & (sim <= 1)).all():
          raise ValueError(f"Invalid simulated PITs at {issue} for {arm}")
        measured = inverse_margins(sim[None], _LEVELS, q[i : i + 1])[0]
        draws = np.column_stack([measured, derive(measured, MODELED, DERIVED)])
        rows.append(
          score_case(
            cases.station,
            issue,
            arm,
            cases.y[i],
            draws,
            scale,
            -logcop - logpdf[i].sum(),
          )
        )
        if cfg.save_draws:
          samples.setdefault(arm, []).append(draws.astype(np.float32))
  if samples:
    np.savez(
      out / "draws.npz",
      allow_pickle=False,
      issue=cases.issue[cases.test],
      variables=MODELED + DERIVED,
      **{k: np.stack(v) for k, v in samples.items()},
    )
  pd.DataFrame(rows).to_parquet(out / "scores.parquet", index=False)
