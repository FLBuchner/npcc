"""Print A1's added summary values beside the values expected at L = 365.

Usage: ``python scripts/paper/a1_additions/check.py DIR [DIR ...]``, each
``DIR`` a folder holding the summary tables, either as ``npcc-application
collect`` writes them (``summary_<name>.csv``) or as ``npcc-summary a1``
passes them through (``a1_<name>.csv``). The expected values are those
the Experiments session and the plan (npcc-paper PR #8) state for L = 365,
from float32 draws; a value at L = 730 is printed with no expectation, but
for the stations with fewer vine members than k, beside a partial read.
Nothing is asserted here: the summary's own checks refuse to write when
they fail, and this script only sets the numbers side by side.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

CHAIN, VINE, INDEP, RECAL = (
  "chain-mixture",
  "vine-mixture",
  "independence",
  "recal",
)

#: (score, primary, reference) -> (mean, low, high) at L = 365.
PAIRED = {
  ("joint_nll", CHAIN, INDEP): (-0.270, -0.321, -0.226),
  ("energy", CHAIN, INDEP): (0.0014, -0.0023, 0.0050),
  ("variogram", CHAIN, INDEP): (0.0021, 0.0009, 0.0032),
  ("crps_dew_point_temperature", CHAIN, INDEP): (-0.043, -0.065, -0.018),
  ("crps_water_vapor_mixing_ratio", CHAIN, INDEP): (-0.019, -0.028, -0.010),
  ("energy", VINE, CHAIN): (0.011, 0.005, 0.016),
  ("variogram", VINE, CHAIN): (0.005, 0.003, 0.006),
}
#: (minuend, subtrahend) -> (mean, low, high) at L = 365, log score.
RECAL_PAIRED = {(CHAIN, RECAL): (-0.284, -0.318, -0.250)}
#: (table, score, minuend, subtrahend) -> (mean, low, high) at L = 365.
ADDED = {
  ("crps_margins", "crps_air_temperature", VINE, INDEP): (0.0, 0.0, 0.0),
  ("same_margins", "energy", CHAIN, INDEP): (-0.0025, -0.0034, -0.0017),
}
#: pair -> (distance mean, min, max, independence part, share) at L = 365.
PAIRS = {
  "T,RH": (5.12, 1.82, 12.29, 0.06003, 0.975),
  "RH,p": (113.85, 73.66, 133.63, 0.00134, 0.022),
  "T,p": (118.98, 77.12, 136.96, 0.00021, 0.003),
}
#: column of the overall case counts -> expected value at L = 365.
COUNTS = {
  "stations": 131,
  "test_days": 47471,
  "test_days_min": 344,
  "test_days_max": 363,
  "test_rh100": 2088,
  "scored_days_min": 50,
  "scored_days_max": 52,
  "scored_dates": 52,
  "training_days": 187007,
  "training_days_min": 1271,
  "training_days_max": 1434,
  "training_rh100": 8230,
}
#: The case counts' training columns, named so that none reads as the
#: constant copulas' data: ``training_days`` is every training day, the
#: count the paper's 1,271 to 1,434 days per station belong to.
TRAINING_LABELS = {
  "training_days": "training days",
  "training_days_min": "training days, fewest per station",
  "training_days_max": "training days, most per station",
  "training_rh100": "training days at RH = 100",
}
#: The training days with pseudo-observations at L = 365, the constant
#: copulas' data: every training day but each station's first 65
#: (``min_history`` 64 and one pending row), which have no forecast.
PSEUDO_OBS_TRAINING = 178492
#: Training days per station with no pseudo-observation.
NO_PSEUDO_OBS = 65

#: L -> station -> vine members, for the stations holding fewer structures
#: than a station can (3 at d = 3, below k = 5), at L = 365.
MEMBERS_BELOW_POSSIBLE = {365: {5: 2, 43: 2, 110: 2}}
#: What a partial read of L = 730 found, before every cell was in.
MEMBERS_730_PARTIAL = "s003, s014, s043 below 3 in a partial read, one at 1"


def _table(folders: list[Path], name: str) -> pd.DataFrame:
  """The summary table ``name`` of the first folder that holds it."""
  for folder in folders:
    for stem in (f"summary_{name}", f"a1_{name}"):
      for suffix, read in (
        (".csv", pd.read_csv),
        (".parquet", pd.read_parquet),
      ):
        path = folder / f"{stem}{suffix}"
        if path.is_file():
          return read(path)
  print(f"  (no {name} table in {', '.join(map(str, folders))})")
  return pd.DataFrame()


def _interval(mean: float, low: float, high: float) -> str:
  return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"


def _line(label: str, got: str, expected: str) -> None:
  print(f"  {label:<58} {got:<34} expected {expected}")


def _paired(folders: list[Path]) -> None:
  print("Paired differences (summary_paired, summary_paired_recal)")
  paired = _table(folders, "paired")
  if not paired.empty:
    for row in paired.itertuples(index=False):
      key = (row.score, row.primary, row.reference)
      expected = PAIRED.get(key) if row.context_length == 365 else None
      shown = row.score == "variogram_centered" or key == (
        "joint_nll",
        CHAIN,
        "chain",
      )
      if expected is None and not shown:
        continue
      _line(
        f"L={row.context_length} {row.score}: {row.primary} - {row.reference}",
        _interval(row.primary_minus_reference, row.low, row.high),
        _interval(*expected) if expected else "(no value fixed)",
      )
  recal = _table(folders, "paired_recal")
  if not recal.empty:
    for row in recal.itertuples(index=False):
      key = (row.minuend, row.subtrahend)
      expected = RECAL_PAIRED.get(key) if row.context_length == 365 else None
      if expected is None:
        continue
      _line(
        f"L={row.context_length} joint_nll: {row.minuend} - {row.subtrahend}",
        _interval(row.mean, row.low, row.high),
        _interval(*expected),
      )


def _added(folders: list[Path]) -> None:
  for name in ("crps_margins", "same_margins"):
    print(f"Added after the L = 365 results: {name}")
    table = _table(folders, f"added_after_l365_{name}")
    for row in table.itertuples(index=False):
      key = (name, row.score, row.minuend, row.subtrahend)
      expected = ADDED.get(key) if row.context_length == 365 else None
      _line(
        f"L={row.context_length} {row.score}: {row.minuend} - {row.subtrahend}",
        _interval(row.mean, row.low, row.high),
        _interval(*expected) if expected else "(none)",
      )
    if name == "same_margins" and not table.empty:
      gap = table["margins_crps_max_abs_diff"].max()
      _line("T, RH, p CRPS gap between arms", f"{gap:.3g}", "0")


def _pairs(folders: list[Path]) -> None:
  print("Added after the L = 365 results: variogram_shares")
  shares = _table(folders, "added_after_l365_variogram_shares")
  for row in shares.to_dict("records"):
    pair, length = str(row["pair"]), int(row["context_length"])
    expected = PAIRS.get(pair) if length == 365 else None
    got = (
      f"{row['distance_mean']:.2f} ({row['distance_min']:.2f}-"
      f"{row['distance_max']:.2f}), part {row['part_independence']:.5f}, "
      f"share {100 * row['share_independence']:.1f}%"
    )
    want = (
      f"{expected[0]:.2f} ({expected[1]:.2f}-{expected[2]:.2f}), part "
      f"{expected[3]:.5f}, share {100 * expected[4]:.1f}%"
      if expected
      else "(none)"
    )
    print(f"  L={length} {pair}: {got}")
    print(f"  {'':<8} expected {want}")
    arms = [row[f"share_{a}"] for a in ("chain", "vine", "independence")]
    spread = 100 * (max(arms) - min(arms))
    _line(
      f"L={length} {pair}: spread of the arms' shares",
      f"{spread:.2f} pp",
      "<= 0.1 pp",
    )


def _counts(folders: list[Path]) -> None:
  print("Case counts (summary_case_counts, part = overall)")
  counts = _table(folders, "case_counts")
  if counts.empty:
    return
  overall = counts[counts["part"] == "overall"]
  for row in overall.to_dict("records"):
    length = int(row["context_length"])
    for column in [*COUNTS, "scored_days", "scored_rh100"]:
      expected = COUNTS.get(column) if length == 365 else None
      label = TRAINING_LABELS.get(column)
      _line(
        f"L={length} {column}" + (f" ({label})" if label else ""),
        f"{int(row[column]):,}",
        f"{expected:,}" if expected is not None else "(none)",
      )
    for column in ("test_chain_warmup", "scored_chain_warmup"):
      _line(
        f"L={length} {column} (stations)",
        f"{int(row[column])} ({int(row[f'{column}_stations'])})",
        "0 at L = 365; station 103's first 17 test days at L = 730",
      )
  _pseudo_obs(folders, overall)


def _pseudo_obs(folders: list[Path], overall: pd.DataFrame) -> None:
  print(
    "Training days with pseudo-observations, the constant copulas' data "
    "(summary_added_after_l365_constant_checks)"
  )
  checks = _table(folders, "added_after_l365_constant_checks")
  if checks.empty:
    return
  days = overall.set_index("context_length")
  for row in checks.to_dict("records"):
    length = int(row["context_length"])
    fitted = int(row["training_days_with_pseudo_obs"])
    expected = PSEUDO_OBS_TRAINING if length == 365 else None
    _line(
      f"L={length} training_days_with_pseudo_obs",
      f"{fitted:,}",
      f"{expected:,}" if expected is not None else "(none)",
    )
    if length in days.index:
      missing = int(days.loc[length, "training_days"]) - fitted
      stations = int(days.loc[length, "stations"])
      _line(
        f"L={length} training days without one",
        f"{missing:,} ({missing / stations:g} per station)",
        f"{NO_PSEUDO_OBS} per station (min_history 64, one pending row)",
      )


def _members(folders: list[Path]) -> None:
  print("Added after the L = 365 results: members (per station, no refit)")
  members = _table(folders, "added_after_l365_members")
  if members.empty:
    return
  stations = members[members["part"] == "station"]
  # Collected with --onedir, the run's structures are those of
  # vine-averaged, and vine holds the one-direction members where the pass
  # reached the cell.
  vine = (
    "vine-averaged" if "vine-averaged_members" in members.columns else "vine"
  )
  for row in members[members["part"] == "overall"].to_dict("records"):
    length = int(row["context_length"])
    possible = int(row[f"{vine}_members_possible"])
    mine = stations[stations["context_length"] == length]
    below = mine[mine[f"{vine}_members"] < possible].sort_values("station")
    got = ", ".join(
      f"s{int(s):03d}: {int(m)}"
      for s, m in zip(below["station"], below[f"{vine}_members"], strict=True)
    )
    expected = MEMBERS_BELOW_POSSIBLE.get(length)
    if expected is not None:
      want = ", ".join(f"s{s:03d}: {m}" for s, m in expected.items())
      count = f"{len(expected)} below {possible}"
    else:
      want = MEMBERS_730_PARTIAL if length == 730 else "(none)"
      count = "(no value fixed)"
    _line(
      f"L={length} stations {int(row['stations'])}, vine members "
      f"{int(row[f'{vine}_members_min'])}-{int(row[f'{vine}_members_max'])}",
      f"{len(below)} below {possible} (k = {int(row['k'])})",
      count,
    )
    print(f"    below {possible}: {got or '(none)'}")
    print(f"    expected {want}")
    low, high = int(row["chain_members_min"]), int(row["chain_members_max"])
    if low != high:
      counts = mine["chain_members"].value_counts().sort_index()
      shown = ", ".join(f"{int(c)}: {int(n)}" for c, n in counts.items())
      print(f"    chain orders vary: stations by orders {shown}")
    else:
      print(f"    chain orders: {low} at every station")


def _unsaturated(folders: list[Path]) -> None:
  print(
    "Added after the L = 365 results: logscore_rh_lt100 "
    "(beside the value on every test day)"
  )
  table = _table(folders, "added_after_l365_logscore_rh_lt100")
  if table.empty:
    return
  paired = _table(folders, "paired")
  recal = _table(folders, "paired_recal")
  everyday: dict[tuple[int, str, str, str], tuple[float, float, float]] = {}
  for row in paired.itertuples(index=False):
    if row.score == "joint_nll":
      everyday[(row.context_length, "paired", row.primary, row.reference)] = (
        row.primary_minus_reference,
        row.low,
        row.high,
      )
  for row in recal.itertuples(index=False):
    key = (row.context_length, "paired_recal", row.minuend, row.subtrahend)
    everyday[key] = (row.mean, row.low, row.high)
  counts = _table(folders, "case_counts")
  overall = (
    counts[counts["part"] == "overall"].set_index("context_length")
    if not counts.empty
    else pd.DataFrame()
  )
  for length, group in table.groupby("context_length"):
    first = group.iloc[0]
    left_out = int(first["n_cases_all"]) - int(first["n_cases"])
    rh100 = (
      f"{int(overall.loc[length, 'test_rh100']):,}"
      if length in overall.index
      else "(no case counts)"
    )
    _line(f"L={length} test days left out (RH = 100)", f"{left_out:,}", rh100)
    for row in group.itertuples(index=False):
      key = (row.context_length, row.mirrors, row.primary, row.reference)
      every = everyday.get(key)
      _line(
        f"L={row.context_length} {row.mirrors}: {row.primary} - "
        f"{row.reference}",
        _interval(row.primary_minus_reference, row.low, row.high),
        f"all days {_interval(*every)}" if every else "(no all-day row)",
      )


def _unsaturated_arms(folders: list[Path]) -> None:
  print(
    "Added after the L = 365 results: table_a1a_rh_lt100 (every arm less "
    "the chain mixture and less the one-direction vine, RH < 100)"
  )
  paths = [f / "table_a1a_rh_lt100.csv" for f in folders]
  found = [p for p in paths if p.is_file()]
  if not found:
    print(f"  (no table_a1a_rh_lt100 in {', '.join(map(str, folders))})")
    return
  table = pd.read_csv(found[0])
  for row in table.itertuples(index=False):
    chain = _interval(
      row.diff_chain_mean, row.diff_chain_low, row.diff_chain_high
    )
    vine = (
      _interval(row.diff_mean, row.diff_low, row.diff_high)
      if pd.notna(row.diff_mean)
      else "(no one-direction vine)"
    )
    label = (
      f"L={row.context_length} {row.arm} ({row.n_cases} of {row.n_cases_all})"
    )
    print(f"  {label:<58} - chain {chain}   - vine {vine}")


def _checks(folders: list[Path]) -> None:
  print("Built-in checks (summary_added_after_l365_checks)")
  checks = _table(folders, "added_after_l365_checks")
  for row in checks.to_dict("records"):
    for column, value in row.items():
      if column not in {"added_after_l365", "context_length", "source"}:
        _line(f"L={row['context_length']} {column}", f"{value:.3g}", "")


def main(argv: list[str]) -> int:
  """Print every value beside its expectation.

  Parameters
  ----------
  argv : list of str
      The folders holding the summary tables.

  Returns
  -------
  int
      The exit status.
  """
  if not argv:
    print(__doc__)
    return 2
  folders = [Path(a) for a in argv]
  _paired(folders)
  _added(folders)
  _pairs(folders)
  _counts(folders)
  _members(folders)
  _unsaturated(folders)
  _unsaturated_arms(folders)
  _checks(folders)
  return 0


if __name__ == "__main__":
  raise SystemExit(main(sys.argv[1:]))
