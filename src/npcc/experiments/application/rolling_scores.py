"""Score rolling weather forecasts on three measured and two derived scales."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from npcc.experiments.application.derived import (
  DEW_POINT,
  MIXING_RATIO,
  PRESSURE,
  RELATIVE_HUMIDITY,
  TEMPERATURE,
  physical_violations,
)
from npcc.experiments.application.joint_scores import (
  energy_score,
  variogram_score,
)
from npcc.experiments.application.scores import (
  _uniformity,
  date_block_interval,
  sample_crps_column,
)

MODELED = (TEMPERATURE, RELATIVE_HUMIDITY, PRESSURE)
DERIVED = (DEW_POINT, MIXING_RATIO)
_VARIABLES = MODELED + DERIVED
_CASE = ["station", "issue"]
_PRIMARY = (
  "joint_nll_modeled",
  "energy",
  "variogram",
  "energy_trhp",
  "variogram_trhp",
)


def score_case(
  station: int,
  issue: np.datetime64,
  arm: str,
  observed: np.ndarray,
  draws: np.ndarray,
  scale: np.ndarray,
  joint_nll: float,
) -> dict[str, object]:
  """Score a single issue, keeping the likelihood on measured responses.

  Parameters
  ----------
  station : int
      Station identifier.
  issue : numpy.datetime64
      Forecast initialization.
  arm : str
      Dependence model.
  observed : numpy.ndarray, shape (5,)
      Temperature, humidity, pressure, dew point and mixing ratio.
  draws : numpy.ndarray, shape (m, 5)
      Draws on the observation scales. Shuffle mixture members before
      scoring because the energy score pairs the two halves of the sample.
  scale : numpy.ndarray, shape (5,)
      Training standard deviations for the multivariate sample scores.
  joint_nll : float
      Negative log density of the three measured variables.

  Returns
  -------
  dict
      Case identifiers, scores and proportions of physically invalid draws.
  """
  if observed.shape != (5,) or draws.ndim != 2 or draws.shape[1] != 5:
    raise ValueError(
      "Rolling observations and draws must have shapes (5,) and (m, 5); "
      f"got {observed.shape} and {draws.shape}"
    )
  if scale.shape != (5,) or not (np.isfinite(scale) & (scale > 0)).all():
    raise ValueError(
      f"Training scales must be five positive finite values; got {scale}"
    )
  sampled, seen = draws[None], observed[None]
  x, y = sampled / scale, seen / scale
  metrics = {
    "joint_nll_modeled": float(joint_nll),
    "energy": float(energy_score(x, y)[0]),
    "variogram": float(variogram_score(x, y)[0]),
    "energy_trhp": float(energy_score(x[:, :, :3], y[:, :3])[0]),
    "variogram_trhp": float(variogram_score(x[:, :, :3], y[:, :3])[0]),
  }
  for j, variable in enumerate(_VARIABLES):
    metrics[sample_crps_column(variable)] = float(
      energy_score(sampled[:, :, j : j + 1], seen[:, j : j + 1])[0]
    )
  for check, counts in physical_violations(sampled, _VARIABLES).items():
    metrics[f"violation_{check}"] = float(counts[0] / len(draws))
  if not np.isfinite(list(metrics.values())).all():
    raise ValueError(
      f"Weather scores must be finite; got nonfinite {arm} results"
    )
  return {"station": station, "issue": issue, "arm": arm, **metrics}


def summarize(
  scores: pd.DataFrame,
  margins: pd.DataFrame,
  out: Path,
  *,
  primary: str = "vine-mixture",
) -> None:
  """Write score means, paired date intervals and marginal calibration.

  Parameters
  ----------
  scores : pandas.DataFrame
      One row per station, issue and arm, including ``primary``.
  margins : pandas.DataFrame
      One row per station, issue and measured variable.
  out : pathlib.Path
      Summary directory.
  primary : str, default="vine-mixture"
      The arm every other arm is compared with, case by case.
  """
  if (
    scores.duplicated([*_CASE, "arm"]).any()
    or margins.duplicated([*_CASE, "variable"]).any()
  ):
    raise ValueError("Rolling summaries must have unique case keys")
  expected = pd.MultiIndex.from_frame(scores[_CASE].drop_duplicates())
  if (
    set(margins["variable"]) != set(MODELED)
    or len(margins) != len(expected) * len(MODELED)
    or not pd.MultiIndex.from_frame(margins[_CASE]).difference(expected).empty
  ):
    raise ValueError(
      "Every scored case must have three matching marginal results"
    )
  if (
    primary not in set(scores["arm"])
    or (scores.groupby(_CASE).size() != scores["arm"].nunique()).any()
  ):
    raise ValueError(
      f"The {primary} arm and all references must cover identical cases"
    )

  metrics = [
    c for c in scores if c in _PRIMARY or c.startswith(("crps_", "violation_"))
  ]
  # Give every station equal weight, even with gaps in its issue history.
  by_station = scores.groupby(["arm", "station"])[metrics].mean()
  means = by_station.groupby(level="arm").mean()
  pairs = []
  for metric in _PRIMARY:
    wide = scores.pivot(index=_CASE, columns="arm", values=metric)
    for reference in wide.columns.drop(primary):
      diff = wide[primary] - wide[reference]
      mean, low, high = date_block_interval(
        diff.index.get_level_values("station").to_numpy(),
        diff.index.get_level_values("issue").to_numpy(),
        diff.to_numpy(),
      )
      pairs.append((metric, reference, len(diff), mean, low, high))
  paired = pd.DataFrame(
    pairs,
    columns=[
      "score",
      "reference",
      "n_cases",
      "primary_minus_reference",
      "low",
      "high",
    ],
  )

  rows = []
  for variable, group in margins.groupby("variable"):
    station_means = group.groupby("station")[["crps", "logpdf"]].mean()
    rows.append(
      {
        "variable": variable,
        "crps": station_means["crps"].mean(),
        "nll": -station_means["logpdf"].mean(),
        "mean_pit": group["pit"].mean(),
        **_uniformity(group["pit"].to_numpy()),
      }
    )
  out.mkdir(parents=True, exist_ok=True)
  means.to_csv(out / "rolling_scores.csv")
  paired.to_csv(out / "rolling_paired.csv", index=False)
  pd.DataFrame(rows).to_csv(out / "rolling_margins.csv", index=False)
