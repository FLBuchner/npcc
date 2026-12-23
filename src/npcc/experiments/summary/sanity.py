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

**Standard errors.** A cell here is one DGP, ``d``, ``n`` and margin backend
-- one forecasting cell also one ``L`` and set of native levels. With two or
more replicates its standard error is over replicates, of the paired
differences where two arms are compared. With one, it is the test-point
error of that replicate: the scores' own ``se`` for one arm, and for two arms
the error of their pointwise difference
(:func:`~npcc.experiments.summary.collect.pointwise_pairs`). Rule 2 is also
applied to each replicate on its own, with its test-point error.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments.summary.collect import Collected, pointwise_pairs
from npcc.experiments.summary.simulation import (
  INDEPENDENCE,
  cell_costs,
  full_scores,
  mass_tables,
)

__all__ = ["CHECK_AXES", "check_cells", "projected_seconds"]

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


def projected_seconds(
  costs: pd.DataFrame, projections: pd.DataFrame | None
) -> pd.Series:
  """Each cell's projected wall time, from the most specific projection.

  Parameters
  ----------
  costs : pandas.DataFrame
      :func:`~npcc.experiments.summary.simulation.cell_costs`.
  projections : pandas.DataFrame, or None
      Rows of ``seconds`` keyed by any of the columns ``dgp``, ``d``,
      ``n`` and ``backend``; a missing or empty key matches every value. A
      cell takes the first row that matches it.

  Returns
  -------
  pandas.Series
      Seconds, aligned with ``costs``; ``nan`` without a projection.
  """
  out = pd.Series(math.nan, index=costs.index, dtype=float)
  if projections is None or projections.empty or costs.empty:
    return out
  keys = _present(projections, ("dgp", "d", "n", "backend"))
  for i, cell in costs.iterrows():
    for _, row in projections.iterrows():
      if all(_matches(row[k], cell[k]) for k in keys):
        out[i] = float(row["seconds"])
        break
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
      their ``ratio``, its peak GPU and resident memory and its device.
      ``check_flags``: one row per rule that fired, with ``rule``,
      ``where`` and ``detail``; empty when none did.
  """
  scores = full_scores(collected.tables.get("scores", pd.DataFrame()))
  flags: list[dict[str, object]] = []
  if scores.empty:
    return {"check_flags": pd.DataFrame(columns=["rule", "where", "detail"])}
  axes = _present(scores, CHECK_AXES)
  arm = [*axes, "arm", "metric"]
  units = scores[["cell", *axes, "rep", "arm", "metric", "value", "se"]]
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
    costs["projected"] = projected_seconds(costs, projections)
    costs["ratio"] = costs["seconds"] / costs["projected"]
    for _, row in costs[costs["ratio"] > 2.0].iterrows():
      flags.append(
        {
          "rule": 5,
          "where": str(row["cell"]),
          "detail": f"{row['seconds']:.0f} s against {row['projected']:.0f} s "
          f"projected on {row['device_name']}",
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
