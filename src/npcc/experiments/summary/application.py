"""A1's tables and figure inputs, from the application's finished cells.

A cell of ``npcc-application`` is one station at one context length ``L``.
Every score is first averaged over a station's test issues and each entry
is the mean of the station means; differences between arms are paired
within a station. The uncertainty of A1's paired differences is the
application's date-block bootstrap, resampled jointly over the stations
(:func:`~npcc.experiments.application.scores.date_block_interval`):
Table A1-a computes it from the scores of each test issue, and the
``summary_*`` tables ``npcc-application`` writes beside its cells are
passed through with theirs.

The cells' log scores come from a ``log_scores`` table (one row per issue
and arm, ``joint_nll``) and their draw-based scores from ``draw_scores``
(the scored issues alone); cells that hold both in one ``scores`` table are
read as well.

The vine arms' log scores may come from the one-direction pass instead
(:func:`a1_with_onedir`): the normalized density of the vine's draws takes
the names ``vine-mixture`` and ``vine``, and the averaged vine's scores are
kept as ``vine-mixture-averaged`` and ``vine-averaged``, for the supplement.
Where the paper's vine is the order mixture (``paper_vine = "orders"``),
the pass's ``vine-mixture-orders`` and ``vine-orders`` take those names
instead, and its one-direction arms keep their own.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments._study import read_table
from npcc.experiments.application.scores import (
  CASE,
  CENTERED,
  date_block_interval,
  paired_difference,
  unsaturated_pairs,
)
from npcc.experiments.summary.collect import Collected
from npcc.experiments.summary.simulation import (
  NOT_HELD,
  PAPER_VINE,
  PAPER_VINES,
  describe,
  paper_suffix,
)

__all__ = [
  "A1_DRAWN_ARMS",
  "A1_LOG_ARMS",
  "A1_LOG_SCORE",
  "A1_MAIN_DRAW_SCORES",
  "A1_MAIN_LENGTH",
  "A1_TABLES",
  "AVERAGED",
  "CHAIN_MIXTURE",
  "DRAW_SCORES",
  "NOT_COMPUTED",
  "ONEDIR_ARMS",
  "PITS_RECORD",
  "PRIMARY",
  "SIGN",
  "a1_tables",
  "a1_with_onedir",
  "check_same_pits",
  "onedir_as_vine",
  "stored_pits_digest",
  "vine_arms",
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


def vine_arms(paper_vine: str = PAPER_VINE) -> dict[str, str]:
  """The pass's arms read as the vine, each by the name it takes.

  Parameters
  ----------
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of
      :data:`~npcc.experiments.summary.simulation.PAPER_VINES`.

  Returns
  -------
  dict of str to str
      :data:`ONEDIR_ARMS` for the one-direction vine; for the order
      mixture, ``vine-mixture-orders`` and ``vine-orders`` the same way.
  """
  suffix = paper_suffix(paper_vine)
  return {
    arm.removesuffix("-onedir") + suffix: vine
    for arm, vine in ONEDIR_ARMS.items()
  }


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


def onedir_as_vine(
  logs: pd.DataFrame, onedir: pd.DataFrame, paper_vine: str = PAPER_VINE
) -> pd.DataFrame:
  """Log scores whose vine arms are the paper's vines.

  The paper's vine arms (:func:`vine_arms`, the one-direction ones unless
  ``paper_vine`` names the order mixture) take the names of the averaged
  arms they pair with, so every table that pairs with the vine mixture
  reads the normalized density; the averaged arms are kept under
  :data:`AVERAGED` names, and any other arm of the pass under its own.

  Parameters
  ----------
  logs : pandas.DataFrame
      The run's log scores, one row per case and arm.
  onedir : pandas.DataFrame
      The pass's log scores of the same cells.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of
      :data:`~npcc.experiments.summary.simulation.PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      ``logs`` with its vine arms renamed, and ``onedir``'s rows, the
      paper's vine's under the vine arms' names, its issues of ``logs``'
      type.
  """
  averaged = {arm: arm + AVERAGED for arm in ONEDIR_ARMS.values()}
  mine = onedir.assign(
    arm=onedir["arm"].replace(vine_arms(paper_vine)),
    # A CSV table reads its issues back as text, a parquet one as dates;
    # both tables were written from the same dates, so their texts agree.
    issue=onedir["issue"].astype(logs["issue"].dtype),
  )
  return pd.concat(
    [logs.assign(arm=logs["arm"].replace(averaged)), mine], ignore_index=True
  )


def _cell_length(key: str) -> int | None:
  """The context length of an application cell key, ``s<station>_L<L>``."""
  found = re.fullmatch(r"s\d+_L(\d+)", key)
  return int(found.group(1)) if found else None


#: The file in a one-direction cell that names the stored margins it read:
#: ``{"predictions_sha256": ...}``, the digest :func:`stored_pits_digest`
#: gives the run cell's ``predictions.npz``.
PITS_RECORD = "pits.json"
#: The arrays of ``predictions.npz`` a copula arm added to a cell reads.
_READ_ARRAYS = ("issue", "test", "pits", "logpdf")


def stored_pits_digest(predictions: Path) -> str:
  """A digest of the margins' values an arm added to a cell reads.

  The issues, the test rows, the PITs and the margins' log densities of a
  cell's ``predictions.npz``, by value: the archive's own bytes carry the
  times its members were written.

  Parameters
  ----------
  predictions : pathlib.Path
      A cell's ``predictions.npz``.

  Returns
  -------
  str
      A SHA-256 hex digest.
  """
  digest = hashlib.sha256()
  with np.load(predictions, allow_pickle=False) as stored:
    for name in _READ_ARRAYS:
      values = np.ascontiguousarray(stored[name])
      digest.update(f"{name}{values.shape}{values.dtype}".encode())
      digest.update(values.tobytes())
  return digest.hexdigest()


def check_same_pits(run_cell: Path, onedir_cell: Path) -> None:
  """Refuse a one-direction cell computed from other margins than the run's.

  Every arm a finished cell is given later -- the recalibrated independence
  copula, the one-direction vine -- reads the cell's ``predictions.npz``,
  which the cell writes once, before its ``DONE`` marker. The one-direction
  pass records the digest of what it read (:data:`PITS_RECORD`); the same
  digest of the file the run holds now says that it read the PITs the other
  arms read, whichever of them ran first.

  Parameters
  ----------
  run_cell : pathlib.Path
      The run's cell folder.
  onedir_cell : pathlib.Path
      The one-direction pass's folder of the same cell.

  Raises
  ------
  ValueError
      If the one-direction cell records no digest, or another than the run
      cell's ``predictions.npz`` gives.
  """
  record = onedir_cell / PITS_RECORD
  held = (
    json.loads(record.read_text()).get("predictions_sha256")
    if record.is_file()
    else None
  )
  stored = stored_pits_digest(run_cell / "predictions.npz")
  if held != stored:
    raise ValueError(
      f"the one-direction cell {onedir_cell} must have been computed from "
      f"the PITs in {run_cell / 'predictions.npz'}; got the digest {held} "
      f"against {stored}. Run the one-direction pass on the cell again."
    )


def a1_with_onedir(
  collected: Collected, onedir_dir: Path, paper_vine: str = PAPER_VINE
) -> Collected:
  """The application's cells, their vine log scores the paper's vines.

  Parameters
  ----------
  collected : Collected
      The application's cells, read with :data:`A1_TABLES`.
  onedir_dir : pathlib.Path
      The one-direction pass's output folder for the same run.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of
      :data:`~npcc.experiments.summary.simulation.PAPER_VINES`, whose arms
      the pass must hold (:func:`vine_arms`).

  Returns
  -------
  Collected
      ``collected`` with its ``log_scores`` read through
      :func:`onedir_as_vine`.

  Raises
  ------
  ValueError
      If ``onedir_dir``'s manifest does not hold the signature of every
      input directory's run, a cell read at :data:`A1_MAIN_LENGTH` is
      not done there, or a cell done there read other PITs than the run's
      (:func:`check_same_pits`), or no cell done there holds the paper's
      vine; a cell at another ``L`` may lack its one-direction scores, and
      its vine arms then have no log score.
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
  done = [c for c in cells if (onedir_dir / "cells" / c / "DONE").exists()]
  logs = collected.tables["log_scores"]
  missing = [
    c
    for c in cells
    if c not in done and _cell_length(c) in (A1_MAIN_LENGTH, None)
  ]
  if missing:
    raise ValueError(
      f"every cell read at L = {A1_MAIN_LENGTH} must hold its one-direction "
      f"log scores in {onedir_dir}; got {len(missing)} without them, such as "
      f"{missing[0]}"
    )
  sources = dict(zip(cells, collected.sources["source"], strict=True))
  for c in done:
    check_same_pits(
      Path(str(sources[c])) / "cells" / c, onedir_dir / "cells" / c
    )
  parts = dict(zip(cells, collected.sources["part"], strict=True))
  frames = [
    read_table(onedir_dir / "cells" / c / "log_scores", collected.fmt).assign(
      part=parts[c]
    )
    for c in done
  ]
  onedir = (
    pd.concat(frames, ignore_index=True).infer_objects()
    if frames
    else pd.DataFrame(columns=logs.columns)
  )
  wanted = vine_arms(paper_vine)
  if not onedir.empty and not onedir["arm"].isin(list(wanted)).any():
    raise ValueError(
      f"the pass folder {onedir_dir} must hold the paper's vine's log "
      f"scores, {sorted(wanted)}; got the arms "
      f"{sorted(set(onedir['arm'].astype(str)))}. Pass the folder of a "
      "pass that writes them, or name the vine it holds with --paper-vine."
    )
  return replace(
    collected,
    tables={
      **collected.tables,
      "log_scores": onedir_as_vine(logs, onedir, paper_vine),
    },
  )


def a1_tables(
  collected: Collected,
  *,
  summaries: bool = True,
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """Table A1-a, Figure A1-b and the supplement's margin diagnostics.

  ``vine-mixture`` and ``vine`` below are the paper's vines: the
  one-direction vines unless ``paper_vine`` names the order mixture, read
  through :func:`a1_with_onedir` with the same ``paper_vine``.

  Parameters
  ----------
  collected : Collected
      The application's cells, read with :data:`A1_TABLES`.
  summaries : bool, default=True
      Pass through the ``summary_*`` tables of the input directories, their
      averaged vine log scores relabeled where they read the averaged vine
      as the vine (:func:`_application_summaries`).
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of
      :data:`~npcc.experiments.summary.simulation.PAPER_VINES`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_a1a``: the main table, at :data:`A1_MAIN_LENGTH` alone: each
      score's mean over stations per arm, with ``units`` stations, and
      ``diff_chain_mean``, the arm less the chain mixture paired by
      station (``chain_pairs``), with its 95% date-block interval
      (``diff_chain_low``, ``diff_chain_high``) over the test issues both
      hold; ``sign`` says how it reads (:data:`SIGN`). It holds the log
      score of :data:`A1_LOG_ARMS` and the draw scores
      :data:`A1_MAIN_DRAW_SCORES` of :data:`A1_DRAWN_ARMS`, a blank entry
      giving its reason in ``note`` (:data:`NOT_COMPUTED`). The constant
      copulas' levels are the application's
      ``summary_added_after_l365_constant_station_scores``, its intervals
      need their per-issue tables beside the summaries
      (``constant_log_scores``, ``constant_draw_scores``), and those of
      ``variogram_centered`` need ``rescored_draws``. The averaged vine is
      never a reference. One row is one density: ``vine-mixture`` and
      ``vine`` are the one-direction vines, whose log score comes from
      :func:`a1_with_onedir` and is blank without it; the averaged vines'
      log scores are ``vine-mixture-averaged`` and ``vine-averaged``.
      ``added_after_l365`` marks the scores added after the results at
      L = 365: ``variogram_centered`` from the application's
      ``summary_added_after_l365_station_scores``, the constant copulas'
      scores, and the vines' log scores where they are the one-direction
      pass's.
      ``table_a1a_supplement``: the same layout at every ``L`` (``main``
      true for the main table's rows), then every other entry at every
      ``L``, ``ranked`` false for the averaged
      vines (:func:`_route_a1a`), with ``diff_mean``, the arm less the
      one-direction vine mixture (``pairs``, ``diff_low``, ``diff_high``),
      beside the chain mixture's; blank where the one-direction vine
      mixture has no score. ``a1_<name>``: each
      ``summary_<name>`` table the
      application wrote in an input directory, with its ``source``: the
      paired differences' intervals among them; a constant copulas'
      table, whose vine log score is always the averaged vine's, has its
      vine arms renamed as :func:`_averaged_labels` renames them. Read
      through the one-direction pass, ``a1_added_after_l365_constant_paired``
      and ``a1_added_after_l365_logscore_rh_lt100`` gain the constant
      copulas' log score less the one-direction vine mixture, the latter
      less the chain mixture as well, after their own rows
      (:func:`_constant_onedir`).
      ``table_a1a_rh_lt100``, where the application listed its saturated
      test days (``summary_added_after_l365_saturated_days``): the log
      score's rows of the supplement's layout at every ``L``, every arm
      the per-issue tables hold, without those days (:func:`_unsaturated`),
      with ``n_cases`` and ``n_cases_all``, marked ``added_after_l365``.
      ``figure_a1b``: per station
      and ``L``, the log-score gain of the vine and chain mixtures over
      independence. ``a1_margins``: per
      ``L`` and variable, the mean CRPS and log score over stations, and the
      counts of the margins' test transforms in ten equal bins.
      ``a1_violations``: the share of draws breaking each physical check,
      per ``L`` and arm. ``table_a1_vines``: the log score of the averaged
      vine mixture, both vine densities and the chain mixture side by side
      (:func:`_vines`). An application table whose name one of these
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
  # Read through the one-direction pass, the averaged vines already carry
  # their own names, and the vines' log scores are the pass's.
  onedir = not logs.empty and bool(
    logs["arm"].astype(str).str.endswith(AVERAGED).any()
  )
  if not logs.empty and not onedir:
    # Read without the one-direction pass, the cells' vine log scores are
    # the averaged densities: they take their own names, never the vine's.
    logs = logs.assign(arm=logs["arm"].replace(_AVERAGED_NAMES))
  passed = _application_summaries(collected, paper_vine) if summaries else {}
  added = _added_station_scores(passed, _ADDED_STATION_SCORES)
  constant = _added_station_scores(passed, _CONSTANT_STATION_SCORES)
  parts = [
    _long(logs, ["joint_nll"]),
    _long(draws, [*DRAW_SCORES, *crps]),
    constant,
  ]
  station = pd.concat(
    [p for p in [*parts, added] if not p.empty] or parts, ignore_index=True
  )
  if station.empty:
    return {}
  out: dict[str, pd.DataFrame] = {}
  daily = _daily(logs, draws, collected)
  passed.update(_constant_onedir(passed, daily))
  table = _compared(station, daily)
  saturated = passed.get(_SATURATED_DAYS)
  if saturated is not None:
    out[A1_UNSATURATED] = _unsaturated(daily, saturated)
  table["added_after_l365"] = (
    table["score"].isin(set(added["score"]))
    | table["arm"].isin(set(constant["arm"]))
    | (
      onedir
      & (table["score"] == A1_LOG_SCORE)
      & table["arm"].isin(set(ONEDIR_ARMS.values()))
      & table["mean"].notna()
    )
  )
  out["table_a1a"], out["table_a1a_supplement"] = _route_a1a(table)
  if onedir:
    out["table_a1_vines"] = _vines(table, paper_vine)
  nll = station[station["score"] == "joint_nll"]
  wide = nll.pivot_table(
    index=["station", "context_length"], columns="arm", values="value"
  )
  if "independence" in wide.columns:
    # Without the one-direction pass the vine mixture has no log score,
    # and its column stays, blank.
    gains = {
      arm: wide["independence"] - wide[arm]
      if arm in wide.columns
      else pd.Series(np.nan, index=wide.index)
      for arm in ("vine-mixture", "chain-mixture")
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


def _compared(station: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
  """Each arm's mean, and its differences from both references.

  Per ``L``, score and arm: the mean over stations of the station means
  (``units``, ``mean``), the arm less the one-direction vine mixture
  (``pairs``, ``diff_mean``) and less the chain mixture (``chain_pairs``,
  ``diff_chain_mean``), paired by station, each with its 95% date-block
  interval over the station-issues both hold (:func:`_intervals`).
  """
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
  for reference, prefix in ((PRIMARY, "diff"), (CHAIN_MIXTURE, "diff_chain")):
    table = table.merge(
      _intervals(daily, reference, prefix),
      on=["context_length", "score", "arm"],
      how="left",
    )
  return table


#: The application's table of saturated test days, as it comes through
#: :func:`_application_summaries`.
_SATURATED_DAYS = "a1_added_after_l365_saturated_days"
#: The log score of every arm without the saturated test days.
A1_UNSATURATED = "table_a1a_rh_lt100"


def _unsaturated(daily: pd.DataFrame, saturated: pd.DataFrame) -> pd.DataFrame:
  """Table A1-a's log-score rows without the test days at RH = 100.

  Every arm's per-issue log score, the constant copulas' and the
  one-direction vines' among them, on the station-days the application did
  not list as saturated (``summary_added_after_l365_saturated_days``),
  compared as Table A1-a compares them (:func:`_compared`): less the chain
  mixture and less the one-direction vine mixture, with the same intervals
  and signs. ``n_cases`` counts the station-days kept per ``L`` and arm,
  ``n_cases_all`` every one. A check of how much the saturated days move
  the log score, not a score to rank by: leaving cases out by their
  outcome makes the score improper.
  """
  logs = daily[daily["score"] == A1_LOG_SCORE]
  keys = ["station", "context_length", "issue"]
  wet = saturated[keys].assign(
    issue=pd.to_datetime(saturated["issue"]).astype("datetime64[ns]"),
    saturated=True,
  )
  marked = logs.assign(
    issue=pd.to_datetime(logs["issue"]).astype("datetime64[ns]")
  ).merge(wet.drop_duplicates(keys), on=keys, how="left")
  dry = cast("pd.DataFrame", marked[marked["saturated"].isna()]).drop(
    columns="saturated"
  )
  station = cast(
    "pd.DataFrame",
    dry.groupby(["station", "context_length", "arm", "score"])["value"]
    .mean()
    .reset_index(),
  )
  table = _compared(station, dry)
  counts = ["context_length", "arm"]
  kept = cast("pd.Series", dry.groupby(counts).size()).rename("n_cases")
  every = cast("pd.Series", marked.groupby(counts).size()).rename("n_cases_all")
  table = table.merge(kept.reset_index(), on=counts, how="left").merge(
    every.reset_index(), on=counts, how="left"
  )
  table.insert(0, "added_after_l365", True)
  return table.sort_values(["context_length", "arm"]).reset_index(drop=True)


#: The constant copulas' paired table, as it comes through
#: :func:`_application_summaries`.
_CONSTANT_PAIRED = "a1_added_after_l365_constant_paired"
#: The application's log score without the saturated test days, as it
#: comes through :func:`_application_summaries`.
_LOGSCORE_UNSATURATED = "a1_added_after_l365_logscore_rh_lt100"
#: The constant copulas' arms, as ``npcc-application constant`` names them.
_CONSTANT_ARMS: tuple[str, ...] = (
  "constant-vine",
  "constant-gaussian",
  "constant-tll-vine",
)


def _constant_onedir(
  passed: dict[str, pd.DataFrame], daily: pd.DataFrame
) -> dict[str, pd.DataFrame]:
  """The constant copulas less the one-direction vine, in their tables.

  The constant stage pairs the constant copulas with the vine mixture the
  cells stored, the averaged one, and the application's table without the
  saturated days holds the run's arms alone, so neither sets them against
  the one-direction vine mixture, the paper's vine. Where the per-issue
  log scores hold it (:data:`PRIMARY`, read through :func:`a1_with_onedir`)
  and a constant copula's, each constant copula less it is appended to
  :data:`_CONSTANT_PAIRED`
  (:func:`~npcc.experiments.application.scores.paired_difference`, own
  margins); and, on the days not listed as saturated, each constant copula
  less it and less the chain mixture to :data:`_LOGSCORE_UNSATURATED`
  (:func:`~npcc.experiments.application.scores.unsaturated_pairs`, its
  ``mirrors`` naming the constant copulas' table). Both pair within a case,
  with the date-block interval at its defaults. The rows a table already
  holds stay as they are, the new ones after them with its ``source``. A
  table not passed through is not written.
  """
  logs = daily[daily["score"] == A1_LOG_SCORE]
  out: dict[str, pd.DataFrame] = {}
  paired = passed.get(_CONSTANT_PAIRED)
  if paired is not None and not logs.empty:
    rows: list[dict[str, object]] = []
    for length, group in logs.groupby("context_length"):
      wide = group.pivot(
        index=["station", "issue"], columns="arm", values="value"
      )
      if PRIMARY not in wide.columns:
        continue
      rows.extend(
        {
          "added_after_l365": True,
          **paired_difference(
            wide,
            arm,
            PRIMARY,
            context_length=int(cast("int", length)),
            score=A1_LOG_SCORE,
            margins="own",
          ),
        }
        for arm in _CONSTANT_ARMS
        if arm in wide.columns
      )
    if rows:
      out[_CONSTANT_PAIRED] = _appended(paired, pd.DataFrame(rows))
  unsaturated = passed.get(_LOGSCORE_UNSATURATED)
  saturated = passed.get(_SATURATED_DAYS)
  if unsaturated is not None and saturated is not None and not logs.empty:
    scores = logs.drop(columns="score").rename(columns={"value": A1_LOG_SCORE})
    wet = saturated[CASE].assign(
      issue=pd.to_datetime(saturated["issue"]).astype("datetime64[ns]"),
      saturated=True,
    )
    humidity = (
      scores[CASE]
      .assign(issue=pd.to_datetime(scores["issue"]).astype("datetime64[ns]"))
      .drop_duplicates(CASE)
      .merge(wet.drop_duplicates(CASE), on=CASE, how="left")
    )
    humidity["saturated"] = humidity["saturated"].notna()
    rows_dry = unsaturated_pairs(
      scores,
      humidity,
      _CONSTANT_ARMS,
      (PRIMARY, CHAIN_MIXTURE),
      mirrors=_CONSTANT_PAIRED.removeprefix("a1_"),
    )
    if not rows_dry.empty:
      out[_LOGSCORE_UNSATURATED] = _appended(unsaturated, rows_dry)
  return out


def _appended(table: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
  """``table`` as it is, then ``rows`` in its columns, with its ``source``.

  Every column of ``table`` but ``source`` must be one of ``rows``, so no
  row comes out with a blank its table would not have.
  """
  sources = sorted(set(table["source"].astype(str)))
  rows = rows.assign(source=";".join(sources))
  missing = [c for c in table.columns if c not in rows.columns]
  if missing:
    raise ValueError(
      f"the rows appended to a table must hold its columns; got none for "
      f"{missing}"
    )
  return cast(
    "pd.DataFrame",
    pd.concat([table, rows[list(table.columns)]], ignore_index=True),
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
#: The arms Table A1-a has a log score for, at every ``L``. ``vine-mixture``
#: and ``vine`` are the one-direction densities, those the draws follow;
#: their averaged densities are ``*-averaged`` arms, in the supplement.
A1_LOG_ARMS: tuple[str, ...] = (
  "vine-mixture",
  "chain-mixture",
  "vine",
  "chain",
  "constant-vine",
  "constant-gaussian",
  "recal",
  "independence",
)
#: The arms Table A1-a has draw scores for: the mixtures, the constant
#: copulas and independence.
A1_DRAWN_ARMS: tuple[str, ...] = (
  "vine-mixture",
  "chain-mixture",
  "constant-vine",
  "constant-gaussian",
  "independence",
)
#: The note of a blank entry of Table A1-a's layout: an arm whose scores are
#: not in the inputs, such as the one-direction vines' log score at an
#: ``L`` the one-direction pass did not reach.
NOT_COMPUTED = "not computed"
#: How Table A1-a's differences read, written beside them in ``sign``:
#: every score is negatively oriented, so a positive difference is worse.
SIGN = "arm minus reference; positive is worse than the reference"


def _with_blanks(table: pd.DataFrame, length: object) -> pd.DataFrame:
  """Table A1-a's layout at one ``L``: its entries, a blank row for each gap.

  The layout is the log score of :data:`A1_LOG_ARMS` and the draw scores
  (:data:`A1_MAIN_DRAW_SCORES`) of :data:`A1_DRAWN_ARMS`, in that order; a
  blank row has ``units`` 0 and its reason in ``note``.
  """
  order = [*dict.fromkeys([*A1_LOG_ARMS, *A1_DRAWN_ARMS])]
  scores = [A1_LOG_SCORE, *A1_MAIN_DRAW_SCORES]
  layout = [(arm, A1_LOG_SCORE) for arm in A1_LOG_ARMS] + [
    (arm, score) for arm in A1_DRAWN_ARMS for score in A1_MAIN_DRAW_SCORES
  ]
  mine = table[table["context_length"] == length]
  held = set(zip(mine["arm"], mine["score"], strict=True))
  blanks = [
    {
      "context_length": length,
      "score": score,
      "arm": arm,
      "units": 0,
      "added_after_l365": True,
      "note": NOT_COMPUTED,
    }
    for arm, score in layout
    if (arm, score) not in held
  ]
  keep = np.array([c in set(layout) for c in zip(mine["arm"], mine["score"])])
  out = mine[keep].assign(note="")
  if blanks:
    out = pd.concat([out, pd.DataFrame(blanks)], ignore_index=True)
  out = out.assign(
    arm_order=out["arm"].map({a: i for i, a in enumerate(order)}),
    score_order=out["score"].map({c: i for i, c in enumerate(scores)}),
  ).sort_values(["arm_order", "score_order"])
  return cast(
    "pd.DataFrame",
    out.drop(columns=["arm_order", "score_order"]).reset_index(drop=True),
  )


def _route_a1a(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Table A1-a at :data:`A1_MAIN_LENGTH`, and the supplement's.

  Both hold Table A1-a's layout (:func:`_with_blanks`), the main table at
  :data:`A1_MAIN_LENGTH`, against the chain mixture alone, and the
  supplement at every ``L``, against the one-direction vine mixture as
  well, ``main`` marking the main table's rows. Every
  other entry follows in the supplement at every ``L``: the averaged
  vines' log score (``*-averaged``, ``ranked`` false), the uncentered
  variogram score, the scores over five variables and the margins' CRPS.
  """
  table = table.assign(sign=SIGN)
  lengths = sorted(set(table["context_length"]) | {A1_MAIN_LENGTH})
  layouts = {length: _with_blanks(table, length) for length in lengths}
  main = layouts[A1_MAIN_LENGTH].drop(
    columns=["pairs", "diff_mean", "diff_low", "diff_high"], errors="ignore"
  )
  main["sign"] = SIGN
  laid = {
    (length, arm, score)
    for length, frame in layouts.items()
    for arm, score in zip(frame["arm"], frame["score"], strict=True)
  }
  rest = table[
    [
      key not in laid
      for key in zip(
        table["context_length"], table["arm"], table["score"], strict=True
      )
    ]
  ].assign(note="")
  supplement = pd.concat(
    [
      *(
        frame.assign(main=length == A1_MAIN_LENGTH)
        for length, frame in layouts.items()
      ),
      rest.assign(main=False),
    ],
    ignore_index=True,
  )
  supplement["sign"] = SIGN
  supplement["ranked"] = ~supplement["arm"].astype(str).str.endswith(AVERAGED)
  return main, cast("pd.DataFrame", supplement)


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


#: The constant copulas' station means, as they come through
#: :func:`_application_summaries`.
_CONSTANT_STATION_SCORES = "a1_added_after_l365_constant_station_scores"
#: The prefix of the constant copulas' summary tables, whose vine log
#: score is the averaged vine's whatever the collect read.
_CONSTANT_SUMMARIES = "summary_added_after_l365_constant_"


def _added_station_scores(
  summaries: dict[str, pd.DataFrame], name: str
) -> pd.DataFrame:
  """The station means of a table added after L = 365, long layout."""
  columns = ["station", "context_length", "arm", "score", "value"]
  frame = summaries.get(name)
  if frame is None or frame.empty:
    return pd.DataFrame(columns=columns)
  return cast("pd.DataFrame", frame[columns])


#: The per-issue tables beside the summaries that Table A1-a's intervals
#: read: the application's rescored draws (``variogram_centered``) and the
#: constant copulas' log and draw scores, each on its own margins.
_DAILY_TABLES: tuple[str, ...] = (
  "rescored_draws",
  "constant_log_scores",
  "constant_draw_scores",
)
_CASE_COLUMNS: list[str] = ["station", "context_length", "issue", "arm"]


def _read_beside(source: Path, name: str) -> pd.DataFrame | None:
  """The table ``name`` in ``source``, parquet or csv, if there is one."""
  for suffix, read in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
    path = source / f"{name}{suffix}"
    if path.is_file():
      return read(path)
  return None


def _daily(
  logs: pd.DataFrame, draws: pd.DataFrame, collected: Collected
) -> pd.DataFrame:
  """Every score per station, ``L``, test issue and arm, long layout.

  The cells' log and draw scores, then the per-issue tables beside the
  summaries (:data:`_DAILY_TABLES`), on their own margins; a score the
  cells hold is read from them.
  """
  frames = [logs, draws]
  for source in collected.sources["source"].unique():
    for name in _DAILY_TABLES:
      frame = _read_beside(Path(str(source)), name)
      if frame is None:
        continue
      if "margins" in frame.columns:
        frame = frame[frame["margins"] == "own"]
      frames.append(frame)
  scores = {A1_LOG_SCORE, *DRAW_SCORES, CENTERED}
  long = []
  for frame in frames:
    present = [
      c for c in frame.columns if c in scores or str(c).startswith("crps_")
    ]
    if frame.empty or not present or not set(_CASE_COLUMNS) <= set(frame):
      continue
    part = frame[[*_CASE_COLUMNS, *present]].melt(
      id_vars=_CASE_COLUMNS, var_name="score", value_name="value"
    )
    long.append(part.assign(issue=pd.to_datetime(part["issue"])))
  if not long:
    return pd.DataFrame(columns=[*_CASE_COLUMNS, "score", "value"])
  out = pd.concat(long, ignore_index=True).dropna(subset=["value"])
  return cast(
    "pd.DataFrame", out.drop_duplicates([*_CASE_COLUMNS, "score"], keep="first")
  )


def _intervals(
  daily: pd.DataFrame, reference: str, prefix: str
) -> pd.DataFrame:
  """Each arm less ``reference``: its 95% date-block interval, per score.

  Paired within a station and test issue, over the issues both hold
  (:func:`~npcc.experiments.application.scores.date_block_interval`);
  ``<prefix>_low`` and ``<prefix>_high`` per ``L``, score and arm.
  """
  keys = ["context_length", "score", "arm"]
  columns = [*keys, f"{prefix}_low", f"{prefix}_high"]
  rows: list[dict[str, object]] = []
  for key, group in daily.groupby(["context_length", "score"]):
    length, score = cast("tuple[object, str]", key)
    wide = group.pivot(
      index=["station", "issue"], columns="arm", values="value"
    )
    if reference not in wide.columns:
      continue
    for arm in wide.columns:
      diff = (wide[arm] - wide[reference]).dropna()
      if diff.empty:
        continue
      _, low, high = date_block_interval(
        diff.index.get_level_values("station").to_numpy(),
        diff.index.get_level_values("issue").to_numpy(),
        diff.to_numpy(dtype=float),
      )
      rows.append(
        {
          "context_length": length,
          "score": score,
          "arm": arm,
          f"{prefix}_low": low,
          f"{prefix}_high": high,
        }
      )
  return pd.DataFrame(rows, columns=columns)


#: The averaged vine arms' names beside the one-direction ones.
_AVERAGED_NAMES: dict[str, str] = {
  arm: arm + AVERAGED for arm in ONEDIR_ARMS.values()
}


def _vines(table: pd.DataFrame, paper_vine: str) -> pd.DataFrame:
  """The vine mixture's versions and the chain mixture, side by side.

  The log-score rows of :func:`_compared`'s table for the averaged vine
  mixture, the paper's (``vine-mixture``), the other vine density where
  the pass holds it, and the chain mixture, by ``L``, with their
  differences from both references; ``vine_version`` names each, and a
  version no cell holds has a row with ``units`` 0 and ``note`` reading
  so.
  """
  vine = paper_suffix(paper_vine)[1:]
  versions = {
    PRIMARY + AVERAGED: "averaged",
    PRIMARY: vine,
    **{PRIMARY + paper_suffix(v): v for v in PAPER_VINES if v != vine},
    CHAIN_MIXTURE: "chain",
  }
  rows = table[
    (table["score"] == A1_LOG_SCORE) & table["arm"].isin(list(versions))
  ]
  rows = rows.assign(vine_version=rows["arm"].map(versions), note="")
  order = {"averaged": 0, **{v: 1 + i for i, v in enumerate(PAPER_VINES)}}
  order["chain"] = len(order)
  blanks = [
    {
      "context_length": length,
      "score": A1_LOG_SCORE,
      "arm": arm,
      "vine_version": version,
      "units": 0,
      "note": NOT_HELD,
    }
    for length in sorted(set(table["context_length"]))
    for arm, version in versions.items()
    if not ((rows["context_length"] == length) & (rows["arm"] == arm)).any()
  ]
  if blanks:
    rows = pd.concat([rows, pd.DataFrame(blanks)], ignore_index=True)
  rows = rows.assign(
    paper=rows["vine_version"] == vine,
    paper_vine=vine,
    _order=rows["vine_version"].map(order),
  ).sort_values(["context_length", "_order"])
  return cast(
    "pd.DataFrame", rows.drop(columns="_order").reset_index(drop=True)
  )


#: The columns of a summary table that name an arm being compared.
_COMPARED: tuple[str, ...] = ("primary", "reference", "minuend", "subtrahend")


#: How ``selection.json`` records each vine density read as the vine.
_RECORDED: dict[str, str] = {"one-direction": "onedir", "orders": "orders"}


def _summaries_vine(source: Path) -> str:
  """The vine ``source``'s summaries read as the vine.

  ``npcc-application collect --onedir`` records it in ``selection.json``
  (``onedir``); a run folder's own summaries, and a collect without it,
  read the averaged vine (``averaged``).
  """
  path = source / "selection.json"
  if not path.is_file():
    return "averaged"
  recorded: object = json.loads(path.read_text()).get("vine_log_score")
  return _RECORDED.get(str(recorded), "averaged")


def _averaged_labels(
  frame: pd.DataFrame, names: dict[str, str] | None = None
) -> pd.DataFrame:
  """A summary table whose averaged vine log scores take their own names.

  ``names`` maps the vine arms to the names they take,
  :data:`_AVERAGED_NAMES` by default; a summary that read the other vine
  density than the paper's names it the same way, by its suffix.

  Only log-score entries move: rows of ``score = joint_nll``, or every row
  of a table without ``score`` that compares arms (the recal tables, log
  scores alone); and in a table of levels by ``arm``, its ``joint_nll``,
  which goes to a row of its own under the averaged name. The draw scores
  stay the vine's, the draws following the one-direction density.
  """
  names = _AVERAGED_NAMES if names is None else names
  out = frame.copy()
  compared = [c for c in _COMPARED if c in out.columns]
  if compared:
    rows = (
      out["score"] == A1_LOG_SCORE
      if "score" in out.columns
      else pd.Series(True, index=out.index)
    )
    for column in compared:
      out.loc[rows, column] = out.loc[rows, column].replace(names)
  if {"arm", A1_LOG_SCORE} <= set(out.columns):
    vine = out["arm"].isin(list(names))
    keys = [c for c in out.columns if c in ("context_length", "source")]
    moved = out.loc[vine, [*keys, A1_LOG_SCORE]].assign(
      arm=out.loc[vine, "arm"].map(names)
    )
    out.loc[vine, A1_LOG_SCORE] = np.nan
    out = cast("pd.DataFrame", pd.concat([out, moved], ignore_index=True))
  return out


def _onedir_marked(frame: pd.DataFrame) -> pd.DataFrame:
  """A summary table whose one-direction vine log scores are marked added.

  Read through the one-direction pass, a log-score row that compares a
  vine arm (:data:`ONEDIR_ARMS`) compares the pass's density, computed
  after the results at ``L = 365`` were read, so its ``added_after_l365``
  is true, as in Table A1-a. A table without the marker, a score or a
  compared arm is returned as it is; no value changes.
  """
  compared = [c for c in _COMPARED if c in frame.columns]
  if not compared or not {"added_after_l365", "score"} <= set(frame.columns):
    return frame
  vine = frame[compared].isin(set(ONEDIR_ARMS.values())).any(axis=1)
  rows = (frame["score"] == A1_LOG_SCORE) & vine
  out = frame.copy()
  out["added_after_l365"] = out["added_after_l365"].astype(bool) | rows
  return out


def _application_summaries(
  collected: Collected, paper_vine: str = PAPER_VINE
) -> dict[str, pd.DataFrame]:
  """The ``summary_*`` tables of every input directory, by name.

  A directory whose summaries read the averaged vine as the vine
  (:func:`_summaries_vine`) has its vine log scores relabeled
  (:func:`_averaged_labels`), so no table names the averaged density as
  the vine's; one whose summaries read the other vine density than the
  paper's (``paper_vine``) has them relabeled by that density's suffix,
  such as ``vine-mixture-onedir``. In one whose summaries read the paper's
  vine, those log scores are marked added after the results at
  ``L = 365`` (:func:`_onedir_marked`), the constant copulas' tables
  aside, which pair with the averaged vine.
  """
  vine = paper_suffix(paper_vine)[1:]
  found: dict[str, list[pd.DataFrame]] = {}
  for source in collected.sources["source"].unique():
    read = _summaries_vine(Path(str(source)))
    for path in sorted(Path(str(source)).glob("summary_*")):
      if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
      elif path.suffix == ".csv":
        frame = pd.read_csv(path)
      else:
        continue
      if read == "averaged" or path.name.startswith(_CONSTANT_SUMMARIES):
        frame = _averaged_labels(frame)
      elif read != vine:
        other = {arm: f"{arm}-{read}" for arm in ONEDIR_ARMS.values()}
        frame = _averaged_labels(frame, other)
      else:
        frame = _onedir_marked(frame)
      name = "a1_" + path.stem.removeprefix("summary_")
      found.setdefault(name, []).append(frame.assign(source=str(source)))
  return {
    name: pd.concat(frames, ignore_index=True) for name, frames in found.items()
  }
