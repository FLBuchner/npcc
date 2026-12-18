"""Per-lead weather comparisons with paired resampling of issue dates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyvinecopulib.core.extend import to_numpy

from npcc.experiments.application.copulas import (
  _gaussian_correlation,
  _normal_scores,
)
from npcc.experiments.application.derived import derive, physical_violations
from npcc.experiments.application.joint_scores import (
  energy_score,
  joint_nll,
  variogram_score,
)
from npcc.experiments.application.scores import (
  _uniformity,
  date_block_interval,
  sample_crps_column,
)
from npcc.experiments.application.sequence_data import (
  DERIVED,
  LEADS,
  MODELED,
  StationPanel,
)

_CASE = ["station", "issue", "lead_hours"]
_PRIMARY = (
  "joint_nll_modeled",
  "energy",
  "variogram",
  "energy_trhp",
  "variogram_trhp",
)


def _training(panel: StationPanel) -> np.ndarray:
  # A +24 h observation from the final training issue can arrive after
  # the first test forecast. Keep the same training cutoff across blocks.
  return (
    panel.train[:, None]
    & panel.available
    & (panel.available_at <= panel.issue[panel.test][0])
  )


def baseline_copula(
  panel: StationPanel,
  train_pits: np.ndarray,
  indices: np.ndarray,
  uniforms: np.ndarray,
  *,
  arm: str,
) -> tuple[np.ndarray, np.ndarray]:
  """Evaluate one reference copula on the shared base draws.

  Parameters
  ----------
  panel : StationPanel
      Station and availability metadata.
  train_pits : numpy.ndarray
      Chronological PITs for all issues including the scoring targets.
  indices : numpy.ndarray
      Test issue rows to score.
  uniforms : numpy.ndarray
      Independent uniforms with shape (issues, draws, leads, 3).
  arm : str
      Independence or a Gaussian copula fitted separately for each lead.

  Returns
  -------
  tuple of numpy.ndarray
      Copula log densities and simulated PITs.
  """
  if arm == "independence":
    return np.zeros((len(indices), len(LEADS))), uniforms
  if arm != "gaussian":
    raise ValueError(
      f"Reference arm must be gaussian or independence; got {arm}"
    )
  eligible = _training(panel) & np.isfinite(train_pits).all(-1)
  logcop = np.empty((len(indices), len(LEADS)))
  normal = _normal_scores(uniforms)
  for j, lead in enumerate(LEADS):
    history = train_pits[eligible[:, j], j]
    if len(history) < 2:
      raise ValueError(
        f"Gaussian +{lead} h must have two or more training PITs; got {len(history)}"
      )
    corr = _gaussian_correlation(f"Gaussian +{lead} h", history)
    z = _normal_scores(train_pits[indices, j])
    precision = np.linalg.inv(corr) - np.eye(3)
    logcop[:, j] = -0.5 * (
      np.linalg.slogdet(corr)[1] + np.einsum("ni,ij,nj->n", z, precision, z)
    )
    normal[:, :, j] = normal[:, :, j] @ np.linalg.cholesky(corr).T
  return logcop, to_numpy(torch.special.ndtr(torch.from_numpy(normal)))


def score_block(
  panel: StationPanel,
  indices: np.ndarray,
  uniforms: np.ndarray,
  logcop: np.ndarray,
  draws: np.ndarray,
  margin_logpdf: np.ndarray,
  *,
  arm: str,
) -> tuple[pd.DataFrame, np.ndarray]:
  """Score the measured triple and derive the other variables for each draw.

  Parameters
  ----------
  panel : StationPanel
      Station observations and issue times.
  indices : numpy.ndarray
      Test issues in this block.
  uniforms : numpy.ndarray
      Base draws defining the expected simulation layout.
  logcop : numpy.ndarray
      Copula log density per issue and lead.
  draws : numpy.ndarray
      Weather draws of shape (issues, draws, leads, 3).
  margin_logpdf : numpy.ndarray
      Log densities on the three measured scales, by issue and lead.
  arm : str
      Name of the dependence model.

  Returns
  -------
  pandas.DataFrame
      One row per station, issue and lead.
  numpy.ndarray
      All five weather variables in the original draw order.
  """
  if draws.shape != uniforms.shape or draws.shape[2:] != (len(LEADS), 3):
    raise ValueError(
      f"Weather draws must match the base uniforms; got {draws.shape}"
    )
  weather = np.concatenate([draws, derive(draws, MODELED, DERIVED)], axis=-1)
  observed = np.concatenate([panel.y, panel.derived], axis=-1)
  train = _training(panel) & np.isfinite(observed).all(axis=-1)
  scale = np.stack(
    [observed[train[:, j], j].std(axis=0) for j in range(len(LEADS))]
  )
  if not (np.isfinite(scale) & (scale > 0)).all():
    raise ValueError(
      f"Training scales must be positive and finite per lead; got {scale}"
    )
  m = draws.shape[1]
  sampled = weather.transpose(0, 2, 1, 3).reshape(-1, m, 5)
  seen = observed[indices].reshape(-1, 5)
  factors = np.tile(scale, (len(indices), 1))
  x, y = sampled / factors[:, None], seen / factors
  metrics = {
    "joint_nll_modeled": joint_nll(
      logcop.ravel(), margin_logpdf.reshape(-1, 3)
    ),
    "logcop": logcop.ravel(),
    "energy": energy_score(x, y),
    "variogram": variogram_score(x, y),
    "energy_trhp": energy_score(x[:, :, :3], y[:, :3]),
    "variogram_trhp": variogram_score(x[:, :, :3], y[:, :3]),
  }
  variables = (*MODELED, *DERIVED)
  for j, name in enumerate(variables):
    metrics[sample_crps_column(name)] = energy_score(
      sampled[:, :, j : j + 1], seen[:, j : j + 1]
    )
  for check, counts in physical_violations(sampled, variables).items():
    metrics[f"violation_{check}"] = counts / m
  if not all(np.isfinite(v).all() for v in metrics.values()):
    raise ValueError(
      f"Weather scores must be finite; got nonfinite {arm} results"
    )
  frame = pd.DataFrame(
    {
      "station": panel.station,
      "issue": np.repeat(panel.issue[indices], len(LEADS)),
      "lead_hours": np.tile(LEADS, len(indices)),
      "valid": panel.valid[indices].ravel(),
      "source_row": panel.row[indices].ravel(),
      "shifted": panel.shifted[indices].ravel(),
      "arm": arm,
      **metrics,
    }
  )
  return frame, weather


def _paired(scores: pd.DataFrame) -> pd.DataFrame:
  rows = []
  for metric in _PRIMARY:
    wide = scores.pivot(index=_CASE, columns="arm", values=metric)
    if wide.isna().any().any():
      raise ValueError("Paired scores must cover identical cases for all arms")
    if "a3" not in wide:
      continue
    for other in wide.columns.drop("a3"):
      diff = wide["a3"] - wide[other]
      # First pair leads within an issue. A resampled date then moves
      # together across all stations, including all of their leads.
      overall = diff.groupby(level=["station", "issue"]).mean()
      for lead, values in [
        ("overall", overall),
        *((str(h), diff.xs(h, level="lead_hours")) for h in LEADS),
      ]:
        mean, low, high = date_block_interval(
          values.index.get_level_values("station").to_numpy(),
          values.index.get_level_values("issue").to_numpy(),
          values.to_numpy(),
        )
        rows.append((metric, other, lead, len(values), mean, low, high))
  return pd.DataFrame(
    rows,
    columns=[
      "score",
      "reference",
      "lead_hours",
      "n_issues",
      "a3_minus_reference",
      "low",
      "high",
    ],
  )


def summarize(scores: pd.DataFrame, margins: pd.DataFrame, out: Path) -> None:
  """Write per-lead calibration, scores and paired A3 comparisons.

  Parameters
  ----------
  scores : pandas.DataFrame
      Weather case scores, one row per arm and lead.
  margins : pandas.DataFrame
      Marginal scores for the same cases by variable.
  out : pathlib.Path
      Output directory for the summary tables.
  """
  if (
    scores.duplicated([*_CASE, "arm"]).any()
    or margins.duplicated([*_CASE, "variable"]).any()
  ):
    raise ValueError("Sequence summaries must have unique case keys")
  expected = pd.MultiIndex.from_frame(scores[_CASE].drop_duplicates())
  if (
    set(margins["variable"]) != set(MODELED)
    or set(scores["lead_hours"]) != set(LEADS)
    or len(margins) != len(expected) * len(MODELED)
    or not pd.MultiIndex.from_frame(margins[_CASE]).difference(expected).empty
  ):
    raise ValueError(
      "Every scored case must have three matching marginal results"
    )
  if (scores.groupby(["station", "issue", "arm"]).size() != len(LEADS)).any():
    raise ValueError("Sequence reports must have all eight leads per issue")
  out.mkdir(parents=True, exist_ok=True)
  metrics = [
    c for c in scores if c in _PRIMARY or c.startswith(("crps_", "violation_"))
  ]
  shifted = scores.groupby(["station", "issue"])["shifted"].transform("any")
  for name, subset in [("all", scores), ("unshifted", scores[~shifted])]:
    # Match the equal-station weighting in date_block_interval even when
    # some stations have fewer complete issues than others.
    by_station = subset.groupby(["arm", "lead_hours", "station"])[
      metrics
    ].mean()
    by_lead = by_station.groupby(level=["arm", "lead_hours"]).mean()
    by_lead.to_csv(out / f"sequence_scores_{name}.csv")
    _paired(subset).to_csv(out / f"sequence_paired_{name}.csv", index=False)
  rows = []
  for key, group in margins.groupby(["variable", "lead_hours"]):
    assert isinstance(key, tuple)
    variable, lead = key
    rows.append(
      {
        "variable": variable,
        "lead_hours": lead,
        "crps": group["crps"].mean(),
        "nll": -group["logpdf"].mean(),
        "mean_pit": group["pit"].mean(),
        **_uniformity(group["pit"].to_numpy()),
      }
    )
  pd.DataFrame(rows).to_csv(out / "sequence_margins.csv", index=False)
