"""A1's tables and figure inputs, from the application's finished cells.

A cell of ``npcc-application`` is one station at one context length ``L``.
Every score is first averaged over a station's test issues and each entry
is the mean of the station means; differences between arms are paired
within a station. The uncertainty of A1's paired differences is the
application's own -- a date-block bootstrap resampled jointly over the
stations, in the ``summary_*`` tables ``npcc-application`` writes beside
its cells -- and is passed through, not recomputed here.

The cells' log scores come from a ``log_scores`` table (one row per issue
and arm, ``joint_nll``) and their draw-based scores from ``draw_scores``
(the scored issues alone); cells that hold both in one ``scores`` table are
read as well.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments.summary.collect import Collected
from npcc.experiments.summary.simulation import describe

__all__ = ["A1_TABLES", "DRAW_SCORES", "PRIMARY", "a1_tables"]

#: The row tables an application cell may hold.
A1_TABLES: tuple[str, ...] = (
  "scores",
  "log_scores",
  "draw_scores",
  "margins",
  "timing",
)
#: The arm every other is paired with.
PRIMARY = "vine-mixture"
#: The scores of Table A1-a besides the log score, where a cell has them.
DRAW_SCORES: tuple[str, ...] = (
  "energy",
  "variogram",
  "energy_all",
  "variogram_all",
)


def _long(frame: pd.DataFrame, scores: Sequence[str]) -> pd.DataFrame:
  """Station means of each score, one row per station, ``L``, arm, score."""
  present = [s for s in scores if s in frame.columns]
  if frame.empty or not present:
    return pd.DataFrame(
      columns=["station", "context_length", "arm", "score", "value"]
    )
  means = (
    frame.groupby(["station", "context_length", "arm"])[present]
    .mean()
    .reset_index()
  )
  long = means.melt(
    id_vars=["station", "context_length", "arm"],
    var_name="score",
    value_name="value",
  )
  return cast("pd.DataFrame", long)


def a1_tables(collected: Collected) -> dict[str, pd.DataFrame]:
  """Table A1-a, Figure A1-b and the supplement's margin diagnostics.

  Parameters
  ----------
  collected : Collected
      The application's cells, read with :data:`A1_TABLES`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_a1a``: each score's mean over stations per ``L`` and arm, with
      ``units`` stations, and ``diff_mean``, the arm less the vine mixture,
      paired by station; ``added_after_l365`` marks the scores added after
      the results at L = 365, ``variogram_centered`` from the application's
      ``summary_added_after_l365_station_scores``. ``a1_<name>``: each ``summary_<name>`` table the
      application wrote in an input directory, with its ``source``: the
      paired differences' intervals among them. ``figure_a1b``: per station
      and ``L``, the log-score gain of the vine and chain mixtures over
      independence. ``a1_margins``: per
      ``L`` and variable, the mean CRPS and log score over stations, and the
      counts of the margins' test transforms in ten equal bins.
      ``a1_violations``: the share of draws breaking each physical check,
      per ``L`` and arm.
  """
  tables = collected.tables
  logs = tables.get("log_scores", pd.DataFrame())
  draws = tables.get("draw_scores", pd.DataFrame())
  combined = tables.get("scores", pd.DataFrame())
  if logs.empty and not combined.empty:
    logs = combined
  if draws.empty and not combined.empty:
    draws = combined
  crps = [c for c in draws.columns if c.startswith("crps_")]
  summaries = _application_summaries(collected)
  added = _added_station_scores(summaries)
  parts = [_long(logs, ["joint_nll"]), _long(draws, [*DRAW_SCORES, *crps])]
  station = pd.concat(
    [p for p in [*parts, added] if not p.empty] or parts, ignore_index=True
  )
  if station.empty:
    return {}
  out: dict[str, pd.DataFrame] = {}
  means = describe(station, ("context_length", "score", "arm")).drop(
    columns="se"
  )
  primary = station[station["arm"] == PRIMARY][
    ["station", "context_length", "score", "value"]
  ].rename(columns={"value": "primary"})
  paired = station.merge(primary, on=["station", "context_length", "score"])
  paired["diff"] = paired["value"] - paired["primary"]
  diffs = describe(paired, ("context_length", "score", "arm"), "diff").rename(
    columns={"units": "pairs", "mean": "diff_mean"}
  )
  diffs = diffs.drop(columns="se")
  table = means.merge(diffs, on=["context_length", "score", "arm"], how="left")
  table["added_after_l365"] = table["score"].isin(set(added["score"]))
  out["table_a1a"] = table
  nll = station[station["score"] == "joint_nll"]
  wide = nll.pivot_table(
    index=["station", "context_length"], columns="arm", values="value"
  )
  if "independence" in wide.columns:
    gains = {
      arm: wide["independence"] - wide[arm]
      for arm in ("vine-mixture", "chain-mixture")
      if arm in wide.columns
    }
    out["figure_a1b"] = (
      pd.DataFrame(gains)
      .reset_index()
      .sort_values(["context_length", "station"])
    )
  margins = tables.get("margins", pd.DataFrame())
  if not margins.empty:
    out["a1_margins"] = _margin_rows(margins)
  out.update(summaries)
  violations = [c for c in draws.columns if c.startswith("violation_")]
  if violations:
    out["a1_violations"] = (
      draws.groupby(["context_length", "arm"])[violations].mean().reset_index()
    )
  return out


def _margin_rows(margins: pd.DataFrame) -> pd.DataFrame:
  """Per ``L`` and variable: CRPS and log score over stations, PIT bins."""
  rows: list[dict[str, object]] = []
  edges = np.linspace(0.0, 1.0, 11)
  for key, group in margins.groupby(["context_length", "variable"]):
    length, variable = cast("tuple[int, str]", key)
    station = group.groupby("station")[["crps", "logpdf"]].mean()
    counts, _ = np.histogram(group["pit"].to_numpy(dtype=float), bins=edges)
    rows.append(
      {
        "context_length": length,
        "variable": variable,
        "stations": len(station),
        "crps": float(station["crps"].mean()),
        "nll": float(-station["logpdf"].mean()),
        **{f"pit_bin_{i}": int(c) for i, c in enumerate(counts)},
      }
    )
  return pd.DataFrame(rows)


#: The application's table of station means added after the L = 365
#: results, as it comes through :func:`_application_summaries`.
_ADDED_STATION_SCORES = "a1_added_after_l365_station_scores"


def _added_station_scores(summaries: dict[str, pd.DataFrame]) -> pd.DataFrame:
  """The station means the application added after L = 365, long layout."""
  columns = ["station", "context_length", "arm", "score", "value"]
  frame = summaries.get(_ADDED_STATION_SCORES)
  if frame is None or frame.empty:
    return pd.DataFrame(columns=columns)
  return cast("pd.DataFrame", frame[columns])


def _application_summaries(collected: Collected) -> dict[str, pd.DataFrame]:
  """The ``summary_*`` tables of every input directory, by name."""
  found: dict[str, list[pd.DataFrame]] = {}
  for source in collected.sources["source"].unique():
    for path in sorted(Path(str(source)).glob("summary_*")):
      if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
      elif path.suffix == ".csv":
        frame = pd.read_csv(path)
      else:
        continue
      name = "a1_" + path.stem.removeprefix("summary_")
      found.setdefault(name, []).append(frame.assign(source=str(source)))
  return {
    name: pd.concat(frames, ignore_index=True) for name, frames in found.items()
  }
