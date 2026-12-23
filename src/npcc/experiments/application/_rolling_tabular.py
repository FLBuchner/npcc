"""Refit the tabular study's marginal predictors at each forecast issue."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from npcc import QuantileTableConfig, create_backend
from npcc.experiments.application.data import feature_columns
from npcc.experiments.application.emos import emos_for
from npcc.experiments.application.margins import NpccPredictor, Predictor
from npcc.experiments.application.rolling import (
  _EPS,
  _LEVELS,
  _SPECS,
  save_margins,
)
from npcc.experiments.application.rolling_scores import MODELED

if TYPE_CHECKING:
  from npcc.experiments.application.rolling_data import DailyCases


def tabpfn_kwargs(path: Path | None, seed: int) -> dict[str, object]:
  """Use the same local v3 checkpoint settings for margins and pairs."""
  if path is None:
    raise ValueError("TabPFN requires a local checkpoint")
  return {
    "model_version": "v3",
    "model_kwargs": {
      "model_path": str(path),
      "n_estimators": 1,
      "softmax_temperature": 1.0,
      "random_state": seed,
    },
  }


def predictor(cases: DailyCases, j: int) -> tuple[Predictor, np.ndarray]:
  """Build one seasonal EMOS or all-feature TabPFN margin.

  Parameters
  ----------
  cases : DailyCases
      One station on the verification clock.
  j : int
      Measured response index.

  Returns
  -------
  tuple
      Unfitted predictor and its selected covariates in issue order.
  """
  cfg = cases.cfg
  spec = _SPECS[j]
  if cfg.backend == "emos":
    cols = feature_columns(cases.feature_names, "emos", MODELED[j])
    names = [cases.feature_names[col] for col in cols]
    return emos_for(spec.support)(feature_names=names), cases.x[:, cols]
  if cfg.backend != "tabpfn":
    raise ValueError(
      f"Tabular margins must use emos or tabpfn; got {cfg.backend}"
    )
  model = create_backend(
    "tabpfn-quantiles",
    transform=spec.transform,
    quantile_table_config=QuantileTableConfig(),
    eps=_EPS,
    device=cfg.device,
    batch_size=cfg.batch_size,
    backend_kwargs=tabpfn_kwargs(cfg.model_path, cfg.base_seed),
  )
  return NpccPredictor(model), cases.x


def fit_margins(cases: DailyCases, out: Path) -> None:
  """Forecast from verified observations within the rolling context.

  Parameters
  ----------
  cases : DailyCases
      Station data in issue order.
  out : pathlib.Path
      Temporary station margin directory.
  """
  eligible = cases.eligible(cases.y[:, :3])
  if not eligible[cases.test].all():
    raise ValueError("Insufficient margin history for test issues")
  pits = np.full((len(cases.issue), 3), np.nan)
  logpdf = np.full_like(pits, np.nan)
  quantiles = np.full((len(cases.issue), len(_LEVELS), 3), np.nan)
  # Keep the three predictors alive between dates so the shared TabPFN
  # checkpoint remains resident while any one predictor is being refitted.
  models = [predictor(cases, j) for j in range(3)]
  responses = [
    spec.to_model(cases.y[:, j], MODELED[j]) for j, spec in enumerate(_SPECS)
  ]
  for i in np.flatnonzero(eligible):
    slots = cases.indices(np.array([i]))[0]
    past = slots[slots >= 0]
    for j, (model, x) in enumerate(models):
      spec = _SPECS[j]
      y = responses[j]
      model.fit(y[past], x=x[past])
      obs, query = y[i : i + 1], x[i : i + 1]
      p = model.cdf(obs, x=query).item()
      if not 0 <= p <= 1:
        raise ValueError(f"{cases.cfg.backend} PIT must lie in [0, 1]; got {p}")
      # Parametric CDFs can round to an endpoint in the far tails. Apply
      # the tabular study's clipping before passing scores to a pair.
      pits[i, j] = np.clip(p, _EPS, 1 - _EPS)
      if cases.test[i]:
        logpdf[i, j] = model.logpdf(obs, x=query).item() - spec.log_scale
        quantiles[i, :, j] = model.quantiles(_LEVELS, x=query)[0] * spec.scale
  save_margins(cases, out, pits, logpdf, quantiles)
