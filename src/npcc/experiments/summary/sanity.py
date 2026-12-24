"""The experiment plan's sanity checks and stop rules, on the cells there are.

The plan (``paper/jcgs/experiments.md`` in npcc-paper, its section on sanity
checks and stop rules) fixes five rules; a rule that fires pauses the
affected part of a study until the experiments session has looked at it:

1. **Non-finite.** Any non-finite joint or copula divergence.
2. **Negative.** Any arm's mean divergence below 0 by more than 2 standard
   errors within a cell.
3. **Independence wins.** The independence copula's copula divergence below
   that of both decompositions by more than 2 standard errors, for a backend
   in a cell.
4. **Margins swamp the copula** (a flag, not a pause). For a backend, the
   gain over independence within 1 standard error of zero for both
   decompositions, in a cell where another backend gains by more than 3.
5. **Cost.** A cell over twice its projected time. A cell that ran out of
   memory leaves no finished folder, so it shows here only as missing; its
   job's log says why.

**Projected time.** Wall time depends on the device far more than on ``n``
-- on a small GPU test evaluation dominates -- so a cell is projected from
the other finished cells on its own device with its backend and ``d``, by a
line in ``n`` (their mean when they share one ``n``). With fewer than
:data:`MIN_DEVICE_CELLS` of them, it falls back to the projections file,
and ``check_costs`` says so. A cell in :data:`TIMING_EXCLUSIONS` is neither
a reference nor checked: its scores stand, its wall time does not.

**Standard errors.** A cell here is one DGP, ``d``, ``n`` and margin backend
-- one forecasting cell also one ``L`` and set of native levels. With two or
more replicates its standard error is over replicates, of the paired
differences where two arms are compared. With one, it is the test-point
error of that replicate: the scores' own ``se`` for one arm, and for two arms
the error of their pointwise difference
(:func:`~npcc.experiments.summary.collect.pointwise_pairs`). Rule 2 is also
applied to each replicate on its own, with its test-point error. A
forecasting replicate's test points are the days of one series, so its
test-point errors are Newey-West
(:func:`~npcc.experiments.summary.collect.series_errors`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments.summary.collect import (
  Collected,
  pointwise_pairs,
  series_errors,
)
from npcc.experiments.summary.simulation import (
  INDEPENDENCE,
  cell_costs,
  full_scores,
  mass_tables,
)

__all__ = [
  "CHECK_AXES",
  "MIN_DEVICE_CELLS",
  "TIMING_EXCLUSIONS",
  "check_cells",
  "projected_seconds",
]

#: The fewest other cells on one device, with the same backend and ``d``,
#: that project a cell's time; with fewer, the projections file does.
MIN_DEVICE_CELLS = 2

#: Cells whose wall time is not theirs, by key and device, with the reason.
#: Their scores are kept; their time is neither checked nor a reference.
TIMING_EXCLUSIONS: tuple[tuple[str, str, str], ...] = (
  (
    "iid__mixture-4db11428.77cb9a00__d5__n2000__nori__pf5__r0",
    "GRID A100D-20C",
    (
      "vm2 shared with CPU checks of the experiments session from about "
      "22:00 to 22:06 on 2026-12-23, over the end of this cell"
    ),
  ),
)

#: The axes of a cell of the checks: everything but the replicate.
CHECK_AXES: tuple[str, ...] = (
  "setting",
  "dgp",
  "d",
  "n",
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
)


def _present(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
  """The entries of ``columns`` that ``frame`` has, in order."""
  return [c for c in columns if c in frame.columns]


def _over_units(
  frame: pd.DataFrame, by: Sequence[str], value: str, unit_se: str
) -> pd.DataFrame:
  """Mean and error per group: over replicates, or one replicate's own."""
  out = cast(
    "pd.DataFrame",
    frame.groupby(list(by), as_index=False, dropna=False).agg(
      units=(value, "size"),
      mean=(value, "mean"),
      sd=(value, "std"),
      unit_se=(unit_se, "first"),
    ),
  )
  one = out["units"] < 2
  out["se"] = np.where(one, out["unit_se"], out["sd"] / np.sqrt(out["units"]))
  return out.drop(columns=["sd", "unit_se"])


def _series_se(collected: Collected, scores: pd.DataFrame) -> pd.DataFrame:
  """The scores, a forecasting cell's ``se`` replaced by its Newey-West one.

  A forecasting cell's test points are the days of one series, so the
  scores' own error, which treats them as independent, is too small for
  one replicate (:func:`~npcc.experiments.summary.collect.series_errors`).
  """
  if (
    "setting" not in scores.columns
    or not (scores["setting"] == "forecasting").any()
  ):
    return scores
  errors = series_errors(collected)
  if errors.empty:
    return scores
  keys = ["cell", "decomposition", "copula_backend", "metric", "n_test"]
  # A cell read into two parts has the same points, so one error serves.
  errors = errors.drop_duplicates(keys)
  merged = scores.merge(
    errors[[*keys, "se"]].rename(columns={"se": "series_se"}),
    on=keys,
    how="left",
  )
  forecasting = merged["setting"] == "forecasting"
  merged["se"] = merged["se"].where(~forecasting, merged["series_se"])
  return cast("pd.DataFrame", merged.drop(columns="series_se"))


def _matches(wanted: object, value: object) -> bool:
  """Whether a projection's key matches a cell's: empty matches any value.

  A column with an empty entry reads as floats, so ``5.0`` matches ``5``.
  """
  if wanted is None or (isinstance(wanted, float) and math.isnan(wanted)):
    return True
  if str(wanted) == "" or str(wanted) == str(value):
    return True
  try:
    return float(str(wanted)) == float(str(value))
  except ValueError:
    return False


def _file_projection(
  cell: pd.Series, projections: pd.DataFrame | None
) -> float:
  """The first row of the projections file that matches ``cell``."""
  if projections is None or projections.empty:
    return math.nan
  keys = _present(projections, ("dgp", "d", "n", "backend"))
  for _, row in projections.iterrows():
    if all(_matches(row[k], cell[k]) for k in keys):
      return float(row["seconds"])
  return math.nan


def _device_projection(cell: pd.Series, references: pd.DataFrame) -> float:
  """A line in ``n`` through the reference cells, at the cell's ``n``."""
  n = references["n"].astype(float).to_numpy()
  seconds = references["seconds"].astype(float).to_numpy()
  if np.unique(n).size < 2:
    return float(seconds.mean())
  slope, intercept = np.polyfit(n, seconds, 1)
  fitted = float(intercept + slope * float(cell["n"]))
  return fitted if fitted > 0 else float(seconds.mean())


def timing_exclusion(costs: pd.DataFrame) -> pd.Series:
  """The reason each cell's wall time is excluded, ``None`` where it is not.

  Parameters
  ----------
  costs : pandas.DataFrame
      :func:`~npcc.experiments.summary.simulation.cell_costs`.

  Returns
  -------
  pandas.Series
      Aligned with ``costs``; see :data:`TIMING_EXCLUSIONS`.
  """
  reasons = {(key, device): why for key, device, why in TIMING_EXCLUSIONS}
  return pd.Series(
    [
      reasons.get((str(key), str(device)))
      for key, device in zip(costs["cell"], costs["device_name"], strict=True)
    ],
    index=costs.index,
    dtype=object,
  )


def projected_seconds(
  costs: pd.DataFrame, projections: pd.DataFrame | None
) -> pd.DataFrame:
  """Each cell's projected wall time, and where the projection comes from.

  Parameters
  ----------
  costs : pandas.DataFrame
      :func:`~npcc.experiments.summary.simulation.cell_costs`, with
      ``timing_excluded`` from :func:`timing_exclusion`.
  projections : pandas.DataFrame, or None
      The fallback: rows of ``seconds`` keyed by any of the columns
      ``dgp``, ``d``, ``n`` and ``backend``; a missing or empty key matches
      every value. A cell takes the first row that matches it.

  Returns
  -------
  pandas.DataFrame
      Aligned with ``costs``: ``projected`` seconds, ``nan`` without a
      projection or for an excluded cell, and ``projection``, its source.
  """
  out = pd.DataFrame(
    {"projected": math.nan, "projection": ""}, index=costs.index
  )
  if costs.empty:
    return out
  excluded = costs["timing_excluded"].notna()
  for i, cell in costs.iterrows():
    if excluded[i]:
      out.loc[i, "projection"] = "excluded: " + str(cell["timing_excluded"])
      continue
    references = costs[
      ~excluded
      & (costs.index != i)
      & (costs["device_name"] == cell["device_name"])
      & (costs["backend"] == cell["backend"])
      & (costs["d"] == cell["d"])
    ]
    if len(references) >= MIN_DEVICE_CELLS:
      out.loc[i, "projected"] = _device_projection(cell, references)
      out.loc[i, "projection"] = (
        f"{len(references)} cells on {cell['device_name']}"
      )
      continue
    out.loc[i, "projected"] = _file_projection(cell, projections)
    out.loc[i, "projection"] = (
      f"projections file: {len(references)} other cells on "
      f"{cell['device_name']}, fewer than {MIN_DEVICE_CELLS}"
    )
  return out


def check_cells(
  collected: Collected, projections: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
  """Apply the five rules to the collected cells.

  Parameters
  ----------
  collected : Collected
      The cells of one study.
  projections : pandas.DataFrame, or None, optional
      Projected seconds per cell, for rule 5; see :func:`projected_seconds`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``check_table``: each arm's joint and copula divergence per cell, with
      ``units``, ``mean`` and ``se``, and its full mixture's mass, plain
      (``mass``, ``mass_se`` over replicates) and with the chain as control
      variate
      (``mass_cv``, ``mass_cv_se``), the replicates with a mass
      (``mass_units``) and passing the ESS rule (``mass_estimable``), and
      the median ``mass_ess_share`` (see
      :func:`~npcc.experiments.summary.simulation.mass_tables`).
      ``check_units``: the same per replicate, with its test-point ``se``.
      ``check_costs``: each replicate's ``seconds``, ``projected`` and
      their ``ratio``, the ``projection``'s source, ``timing_excluded``,
      the reason its time is set aside if it is, its peak GPU and resident
      memory and its device.
      ``check_flags``: one row per rule that fired, with ``rule``,
      ``where`` and ``detail``; empty when none did.
  """
  scores = full_scores(collected.tables.get("scores", pd.DataFrame()))
  flags: list[dict[str, object]] = []
  if scores.empty:
    return {"check_flags": pd.DataFrame(columns=["rule", "where", "detail"])}
  axes = _present(scores, CHECK_AXES)
  arm = [*axes, "arm", "metric"]
  units = _series_se(collected, scores)[
    ["cell", *axes, "rep", "arm", "metric", "value", "se"]
  ]
  table = _over_units(units, arm, "value", "se")
  masses = mass_tables(collected, scores)
  if masses:
    mass = masses["mass"]
    mass = mass[mass["member"] == "mixture"].rename(
      columns={
        "mean": "mass",
        "se": "mass_se",
        "mean_cv": "mass_cv",
        "se_cv": "mass_cv_se",
        "units": "mass_units",
        "estimable": "mass_estimable",
        "ess_share": "mass_ess_share",
      }
    )
    keys = [c for c in arm if c != "metric" and c in mass.columns]
    columns = [
      "mass",
      "mass_se",
      "mass_cv",
      "mass_cv_se",
      "mass_units",
      "mass_estimable",
      "mass_ess_share",
    ]
    table = table.merge(mass[[*keys, *columns]], on=keys, how="left")

  # Rule 1: any score of any mixture size or test size, not only the full.
  every = collected.tables["scores"]
  bad = every[~np.isfinite(every["value"].to_numpy(dtype=float))]
  for _, row in bad.drop_duplicates(
    ["cell", "decomposition", "metric"]
  ).iterrows():
    flags.append(
      {
        "rule": 1,
        "where": (
          f"{row['cell']} {row['decomposition']}:{row['copula_backend']}"
        ),
        "detail": f"{row['metric']} = {row['value']} (k = {row['k']}, "
        f"n_test = {row['n_test']})",
      }
    )

  # Rule 2, per replicate and per cell.
  for _, row in units.iterrows():
    if row["value"] + 2.0 * row["se"] < 0.0:
      flags.append(
        {
          "rule": 2,
          "where": f"{row['cell']} {row['arm']}",
          "detail": f"{row['metric']} = {row['value']:.4f} +- {row['se']:.4f} "
          "(test points)",
        }
      )
  for _, row in table[table["units"] >= 2].iterrows():
    if row["mean"] + 2.0 * row["se"] < 0.0:
      flags.append(
        {
          "rule": 2,
          "where": _where(row, axes) + f" {row['arm']}",
          "detail": f"{row['metric']} = {row['mean']:.4f} +- {row['se']:.4f} "
          f"over {row['units']} replicates",
        }
      )

  diffs = _paired_with_independence(collected, scores, axes)
  flags.extend(_independence_wins(diffs, axes))
  flags.extend(_margins_swamp(diffs, axes))

  costs = cell_costs(collected)
  if not costs.empty:
    costs["timing_excluded"] = timing_exclusion(costs)
    costs = costs.join(projected_seconds(costs, projections))
    costs["ratio"] = costs["seconds"] / costs["projected"]
    for _, row in costs[costs["ratio"] > 2.0].iterrows():
      flags.append(
        {
          "rule": 5,
          "where": str(row["cell"]),
          "detail": f"{row['seconds']:.0f} s against {row['projected']:.0f} s "
          f"projected on {row['device_name']} ({row['projection']})",
        }
      )
  return {
    "check_table": table,
    "check_units": units,
    "check_costs": costs,
    "check_flags": pd.DataFrame(flags, columns=["rule", "where", "detail"]),
  }


def _where(row: pd.Series, axes: Sequence[str]) -> str:
  """A cell's axes, as one label."""
  return " ".join(f"{a}={row[a]}" for a in axes if a != "setting")


def _paired_with_independence(
  collected: Collected, scores: pd.DataFrame, axes: Sequence[str]
) -> pd.DataFrame:
  """Each arm less the independence copula, per cell, with its error.

  Returns one row per cell (all replicates), arm and metric: ``units``,
  ``mean`` and ``se`` of the arm's divergence less independence's.
  """
  indep = scores[scores["decomposition"] == INDEPENDENCE][
    ["cell", "metric", "value"]
  ].rename(columns={"value": "indep"})
  arms = scores[scores["decomposition"] != INDEPENDENCE].merge(
    indep, on=["cell", "metric"]
  )
  arms["diff"] = arms["value"] - arms["indep"]
  pairs = pointwise_pairs(collected)
  if pairs.empty:
    arms["diff_se"] = math.nan
  else:
    pairs = pairs[pairs["arm_b"] == f"{INDEPENDENCE}:none"].copy()
    pairs["decomposition"] = pairs["arm_a"].str.split(":").str[0]
    pairs["copula_backend"] = pairs["arm_a"].str.split(":").str[1]
    arms = arms.merge(
      pairs[["cell", "decomposition", "copula_backend", "metric", "diff_se"]],
      on=["cell", "decomposition", "copula_backend", "metric"],
      how="left",
    )
  return _over_units(
    arms, [*axes, "arm", "decomposition", "metric"], "diff", "diff_se"
  )


def _independence_wins(
  diffs: pd.DataFrame, axes: Sequence[str]
) -> list[dict[str, object]]:
  """Rule 3: both decompositions' copula divergence above independence's."""
  flags: list[dict[str, object]] = []
  copula = diffs[
    (diffs["metric"] == "copula_kl") & diffs["arm"].isin(["chain", "vine"])
  ]
  for _, group in copula.groupby(list(axes), dropna=False):
    worse = group["mean"] > 2.0 * group["se"]
    if len(group) == 2 and bool(worse.all()):
      first = group.iloc[0]
      detail = "; ".join(
        f"{r['arm']} - independence = {r['mean']:.4f} +- {r['se']:.4f}"
        for _, r in group.iterrows()
      )
      flags.append({"rule": 3, "where": _where(first, axes), "detail": detail})
  return flags


def _margins_swamp(
  diffs: pd.DataFrame, axes: Sequence[str]
) -> list[dict[str, object]]:
  """Rule 4: a backend gains nothing where another gains clearly."""
  flags: list[dict[str, object]] = []
  joint = diffs[
    (diffs["metric"] == "kl") & diffs["arm"].isin(["chain", "vine"])
  ]
  if joint.empty:
    return flags
  joint = joint.assign(gain=-joint["mean"])
  shared = [a for a in axes if a != "backend"]
  for _, group in joint.groupby(shared, dropna=False):
    clear = group[group["gain"] > 3.0 * group["se"]]["backend"].unique()
    for backend, own in group.groupby("backend"):
      flat = (own["gain"].abs() <= own["se"]).all() and len(own) == 2
      others = [b for b in clear if b != backend]
      if flat and others:
        flags.append(
          {
            "rule": 4,
            "where": _where(own.iloc[0], axes),
            "detail": f"gain over independence within 1 SE for both "
            f"decompositions; {', '.join(map(str, others))} gain by > 3 SE",
          }
        )
  return flags
