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

The vine arms' log scores may come from the one-direction pass instead
(:func:`a1_with_onedir`): the normalized density of the vine's draws takes
the names ``vine-mixture`` and ``vine``, and the averaged vine's scores are
kept as ``vine-mixture-averaged`` and ``vine-averaged``, for the supplement.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments._study import read_table
from npcc.experiments.summary.collect import Collected
from npcc.experiments.summary.simulation import describe

__all__ = [
  "A1_DRAWN_ARMS",
  "A1_LOG_ARMS",
  "A1_LOG_SCORE",
  "A1_MAIN_DRAW_SCORES",
  "A1_MAIN_LENGTH",
  "A1_SLOTS",
  "A1_TABLES",
  "A1_UNRANKED_LOG",
  "AVERAGED",
  "CHAIN_MIXTURE",
  "DRAW_SCORES",
  "ONEDIR_ARMS",
  "PRIMARY",
  "a1_tables",
  "a1_with_onedir",
  "onedir_as_vine",
]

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
#: The one-direction pass's arms, each by the averaged arm whose name it
#: takes once read as the vine (:func:`onedir_as_vine`).
ONEDIR_ARMS: dict[str, str] = {
  "vine-mixture-onedir": "vine-mixture",
  "vine-onedir": "vine",
}
#: The suffix the averaged vine arms take beside the one-direction arms.
AVERAGED = "-averaged"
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


def onedir_as_vine(logs: pd.DataFrame, onedir: pd.DataFrame) -> pd.DataFrame:
  """Log scores whose vine arms are the one-direction vines.

  The one-direction arms take the names of the averaged arms they pair with
  (:data:`ONEDIR_ARMS`), so every table that pairs with the vine mixture
  reads the normalized density, the density of the draws ``draw_scores``
  scores; the averaged arms are kept under :data:`AVERAGED` names.

  Parameters
  ----------
  logs : pandas.DataFrame
      The run's log scores, one row per case and arm.
  onedir : pandas.DataFrame
      The one-direction pass's log scores of the same cells.

  Returns
  -------
  pandas.DataFrame
      ``logs`` with its vine arms renamed, and ``onedir``'s rows under the
      vine arms' names, its issues of ``logs``' type.
  """
  averaged = {arm: arm + AVERAGED for arm in ONEDIR_ARMS.values()}
  mine = onedir.assign(
    arm=onedir["arm"].map(ONEDIR_ARMS),
    # A CSV table reads its issues back as text, a parquet one as dates;
    # both tables were written from the same dates, so their texts agree.
    issue=onedir["issue"].astype(logs["issue"].dtype),
  )
  return pd.concat(
    [logs.assign(arm=logs["arm"].replace(averaged)), mine], ignore_index=True
  )


def a1_with_onedir(collected: Collected, onedir_dir: Path) -> Collected:
  """The application's cells, their vine log scores the one-direction ones.

  Parameters
  ----------
  collected : Collected
      The application's cells, read with :data:`A1_TABLES`.
  onedir_dir : pathlib.Path
      The one-direction pass's output folder for the same run.

  Returns
  -------
  Collected
      ``collected`` with its ``log_scores`` read through
      :func:`onedir_as_vine`.

  Raises
  ------
  ValueError
      If ``onedir_dir``'s manifest does not hold the signature of every
      input directory's run, or a cell read is not done there.
  """
  path = onedir_dir / "manifest.json"
  signature = (
    json.loads(path.read_text()).get("signature") if path.is_file() else None
  )
  for source in collected.sources["source"].unique():
    manifest = Path(str(source)) / "manifest.json"
    held = json.loads(manifest.read_text()).get("signature")
    if held != signature:
      raise ValueError(
        f"the one-direction folder {onedir_dir} must hold the signature of "
        f"the run in {source}; got {signature}. Pass the folder the "
        "one-direction pass wrote for this run."
      )
  cells = [str(c) for c in collected.sources["cell"]]
  missing = [
    c for c in cells if not (onedir_dir / "cells" / c / "DONE").exists()
  ]
  if missing:
    raise ValueError(
      f"every cell read must hold its one-direction log scores in "
      f"{onedir_dir}; got {len(missing)} without them, such as {missing[0]}"
    )
  parts = dict(zip(cells, collected.sources["part"], strict=True))
  onedir = pd.concat(
    [
      read_table(onedir_dir / "cells" / c / "log_scores", collected.fmt).assign(
        part=parts[c]
      )
      for c in cells
    ],
    ignore_index=True,
  ).infer_objects()
  logs = collected.tables["log_scores"]
  return replace(
    collected,
    tables={**collected.tables, "log_scores": onedir_as_vine(logs, onedir)},
  )


def a1_tables(
  collected: Collected, *, summaries: bool = True
) -> dict[str, pd.DataFrame]:
  """Table A1-a, Figure A1-b and the supplement's margin diagnostics.

  Parameters
  ----------
  collected : Collected
      The application's cells, read with :data:`A1_TABLES`.
  summaries : bool, default=True
      Pass through the ``summary_*`` tables of the input directories. Their
      vine arms are the run's own, so a summary whose vine arms come from
      :func:`a1_with_onedir` leaves them out; ``npcc-application collect
      --onedir`` writes them with the one-direction vine.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_a1a``: the main table, at :data:`A1_MAIN_LENGTH` alone: each
      score's mean over stations per arm, with ``units`` stations,
      ``diff_mean``, the arm less the vine mixture, and ``diff_chain_mean``,
      the arm less the chain mixture, each paired by station (``pairs``,
      ``chain_pairs``); the log score of :data:`A1_LOG_ARMS` and the draw
      scores :data:`A1_MAIN_DRAW_SCORES` of :data:`A1_DRAWN_ARMS`, and an
      empty row, named in ``slot``, for each arm of :data:`A1_SLOTS` not in
      yet. ``added_after_l365`` marks the scores added after the results at
      L = 365, ``variogram_centered`` from the application's
      ``summary_added_after_l365_station_scores``.
      ``table_a1a_supplement``: the same columns for every other entry,
      every other ``L`` whole, with ``ranked`` false for the averaged
      vines' log score (:data:`A1_UNRANKED_LOG`). ``a1_<name>``: each
      ``summary_<name>`` table the
      application wrote in an input directory, with its ``source``: the
      paired differences' intervals among them. ``figure_a1b``: per station
      and ``L``, the log-score gain of the vine and chain mixtures over
      independence. ``a1_margins``: per
      ``L`` and variable, the mean CRPS and log score over stations, and the
      counts of the margins' test transforms in ten equal bins.
      ``a1_violations``: the share of draws breaking each physical check,
      per ``L`` and arm. An application table whose name one of these
      takes comes through with ``_application`` appended:
      ``a1_margins_application``, the application's ``summary_margins``,
      with the PITs' mean and uniformity in place of the bins.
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
  passed = _application_summaries(collected) if summaries else {}
  added = _added_station_scores(passed)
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
  table = table.merge(
    _paired_with(station, CHAIN_MIXTURE),
    on=["context_length", "score", "arm"],
    how="left",
  )
  table["added_after_l365"] = table["score"].isin(set(added["score"]))
  out["table_a1a"], out["table_a1a_supplement"] = _route_a1a(table)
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
  violations = [c for c in draws.columns if c.startswith("violation_")]
  if violations:
    out["a1_violations"] = (
      draws.groupby(["context_length", "arm"])[violations].mean().reset_index()
    )
  # The application writes a `summary_margins` of its own, without the PIT
  # bins, so a pass-through may share the name of a table computed here.
  for name, frame in passed.items():
    out[f"{name}{_APPLICATION_SUFFIX}" if name in out else name] = frame
  return out


#: Appended to the name of an application table passed through whose name
#: a table computed here already takes, as ``a1_margins_application``.
_APPLICATION_SUFFIX = "_application"


def _paired_with(station: pd.DataFrame, reference: str) -> pd.DataFrame:
  """Each arm less ``reference``, paired by station, per ``L`` and score."""
  keys = ["station", "context_length", "score"]
  other = station[station["arm"] == reference][[*keys, "value"]]
  paired = station.merge(other.rename(columns={"value": "other"}), on=keys)
  paired["diff"] = paired["value"] - paired["other"]
  out = describe(paired, ("context_length", "score", "arm"), "diff")
  return out.drop(columns="se").rename(
    columns={"units": "chain_pairs", "mean": "diff_chain_mean"}
  )


#: The chain mixture, every arm's second reference in Table A1-a.
CHAIN_MIXTURE = "chain-mixture"
#: The context length of the main Table A1-a; every other is the
#: supplement's.
A1_MAIN_LENGTH = 730
#: The main table's log score, on every test day.
A1_LOG_SCORE = "joint_nll"
#: The main table's draw scores, on the scored days: the variogram score
#: is the centered one, the uncentered staying in the supplement.
A1_MAIN_DRAW_SCORES: tuple[str, ...] = (
  "energy",
  "variogram_centered",
  "crps_dew_point_temperature",
  "crps_water_vapor_mixing_ratio",
)
#: The arms the main table has a log score for. The vines' are their
#: one-direction densities, the averaged vines' going to the supplement.
A1_LOG_ARMS: tuple[str, ...] = (
  "vine-mixture-onedir",
  "chain-mixture",
  "vine-onedir",
  "chain",
  "constant-mixture",
  "constant-gaussian",
  "recal",
  "independence",
)
#: The arms the main table has draw scores for: the mixtures, the constant
#: copulas and independence.
A1_DRAWN_ARMS: tuple[str, ...] = (
  "vine-mixture",
  "chain-mixture",
  "constant-mixture",
  "constant-gaussian",
  "independence",
)
#: The main table's arms another workstream adds, by the workstream; until
#: their rows are in, the main table holds an empty row for each, named in
#: ``slot``.
A1_SLOTS: dict[str, str] = {
  "vine-mixture-onedir": "WS-A1ONEDIR",
  "vine-onedir": "WS-A1ONEDIR",
  "constant-mixture": "WS-CONST",
  "constant-gaussian": "WS-CONST",
}
#: The averaged vines, whose log scores are given in the supplement and not
#: ranked.
A1_UNRANKED_LOG: tuple[str, ...] = ("vine-mixture", "vine")


def _route_a1a(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Table A1-a's main entries at :data:`A1_MAIN_LENGTH`, and the rest.

  The main table holds the log score of :data:`A1_LOG_ARMS` and the
  draw scores (:data:`A1_MAIN_DRAW_SCORES`) of :data:`A1_DRAWN_ARMS`, at
  :data:`A1_MAIN_LENGTH`, with an empty row where one of :data:`A1_SLOTS`
  is not in yet. Every other row goes to the supplement, every ``L`` but
  the main one whole, with ``ranked`` false for the averaged vines' log
  score (:data:`A1_UNRANKED_LOG`).
  """
  main_cells = {(arm, A1_LOG_SCORE) for arm in A1_LOG_ARMS} | {
    (arm, score) for arm in A1_DRAWN_ARMS for score in A1_MAIN_DRAW_SCORES
  }
  cell = list(zip(table["arm"], table["score"], strict=True))
  in_main = (table["context_length"] == A1_MAIN_LENGTH).to_numpy() & np.array(
    [c in main_cells for c in cell], dtype=bool
  )
  main = table[in_main].assign(slot="")
  held = set(zip(main["arm"], main["score"], strict=True))
  order = [*dict.fromkeys([*A1_LOG_ARMS, *A1_DRAWN_ARMS])]
  scores = [A1_LOG_SCORE, *A1_MAIN_DRAW_SCORES]
  slots = [
    {
      "context_length": A1_MAIN_LENGTH,
      "score": score,
      "arm": arm,
      "units": 0,
      "added_after_l365": True,
      "slot": A1_SLOTS[arm],
    }
    for arm in order
    for score in scores
    if arm in A1_SLOTS
    and (arm, score) in main_cells
    and (arm, score) not in held
  ]
  if slots:
    main = pd.concat([main, pd.DataFrame(slots)], ignore_index=True)
  main = main.assign(
    arm_order=main["arm"].map({a: i for i, a in enumerate(order)}),
    score_order=main["score"].map({c: i for i, c in enumerate(scores)}),
  ).sort_values(["arm_order", "score_order"])
  main = main.drop(columns=["arm_order", "score_order"]).reset_index(drop=True)
  supplement = table[~in_main].copy()
  supplement["ranked"] = ~(
    supplement["arm"].isin(A1_UNRANKED_LOG)
    & (supplement["score"] == A1_LOG_SCORE)
  )
  return cast("pd.DataFrame", main), cast("pd.DataFrame", supplement)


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
