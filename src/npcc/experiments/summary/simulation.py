"""The simulation studies' tables and figure inputs, S1 to S5 and S4-d.

Each builder takes the collected cells of one study
(:func:`~npcc.experiments.summary.collect.collect`) and returns the tables
the paper's experiment plan fixes for it, by name, as long tables: one row
per entry and metric (``kl``, the joint divergence from the truth, or
``copula_kl``, the copula's alone at the true transforms).

**Units.** The unit of replication is the replicate: one truth, one
training sample and one test design -- in S3 one simulated series. Every
entry is the mean over the units present, ``units`` says how many, and
``se`` is their standard deviation over the square root of ``units``
(``nan`` below two). The test-point error is inside each unit's value.
Differences between arms are paired within a unit. An entry pooled over
DGPs or ``n`` first averages each unit's differences over the pooled cells,
``cells`` of them, then summarizes over units. A partial set of cells gives
the same tables with fewer units.

**Arms.** A cell's arms are named by ``arm``: its decomposition, ``chain``,
``vine`` or ``independence``, with ``-<copula backend>`` appended where the
copula backend is not the cell's margin backend (``vine-tll``). Every arm of
a cell shares its margins. Each mixture is scored at its full size and the
full test design, except in the curve over the mixture size (S4).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np
import pandas as pd
from scipy import special

from npcc.experiments._study import read_table
from npcc.experiments.study.compare import member_agreement
from npcc.experiments.summary.collect import (
  ADOPTABLE,
  CLIP_EPS,
  CONSTANT,
  Collected,
  clipped_points,
  first_member_ratios,
  pointwise_masses,
  unclipped_divergences,
)

logger = logging.getLogger(__name__)

__all__ = [
  "CONSTANT_VERSUS",
  "FALLBACK_TABLES",
  "GAIN_SIZES",
  "INDEPENDENCE",
  "MIN_REPORTED_SHARE",
  "NORMALIZED",
  "NOT_CLEAR",
  "ONEDIR_SUFFIX",
  "ORDERS_SUFFIX",
  "PAPER_VINE",
  "PAPER_VINES",
  "REFERENCES",
  "REFERENCE_ARMS",
  "REFIT_SUFFIX",
  "S1_CHAIN_REFERENCE",
  "S1_REPS",
  "S2_CONTROL_VERSUS",
  "S2_REFERENCE",
  "S4A_COMPARISONS",
  "S4A_FOLDS5_MAX_D",
  "S4A_TRAININGS",
  "S4D_DGPS",
  "S4_PARTS",
  "VINE_KINDS",
  "VINE_VERSIONS",
  "CpuRule",
  "against",
  "averaging_gain",
  "cell_costs",
  "chain_vine_densities",
  "clip_share",
  "constant_table",
  "cpu_rule_table",
  "describe",
  "fewer_points_tables",
  "full_scores",
  "mass_reporting",
  "mass_tables",
  "onedir_cv_tables",
  "paper_suffix",
  "paper_vine_missing",
  "pool",
  "s1_mass_reporting",
  "s1_masses",
  "s1_scores_by_points",
  "s1_tables",
  "s1_vine_differences",
  "s2_control",
  "s2_tables",
  "s2_vine_control",
  "s3_tables",
  "s4_replicates",
  "s4_tables",
  "s4_vine",
  "s4a_fallback_units",
  "s4d_replicates",
  "s4d_tables",
  "s5_tables",
  "unclipped_scores",
  "vine_versions",
]

INDEPENDENCE = "independence"

#: The arms whose fitted copula integrates to one: the chain's factors, the
#: recalibrated independence copula's and the independence copula are each
#: a density, so their mass is one and the control-variate correction leaves
#: them as scored. So are the constant copulas (decomposition
#: :data:`~npcc.experiments.summary.collect.CONSTANT`: ``constant-vine``,
#: ``constant-gaussian``, ``constant-tll-vine``, ``constant-recal-vine``,
#: ``constant-recal-gaussian``), whose mass is not estimated at all: they
#: are as scored on every replicate, in both corrections. Every other arm
#: -- the vine in any training -- is corrected by its own.
NORMALIZED: tuple[str, ...] = ("chain", "recal", INDEPENDENCE, CONSTANT)

#: S2's reference: the constant copulas' TLL vine (``constant-tll-vine``),
#: the one implementation every study shares, read with ``--arm constant``.
S2_REFERENCE: Mapping[str, object] = {
  "decomposition": CONSTANT,
  "copula_backend": "tll-vine",
}

#: The suffix of a one-direction vine's label, such as
#: ``vine-folds10-onedir``: one Rosenblatt direction of the vine, a density
#: whose mass is one, so it is never corrected, plain or control-variate.
ONEDIR_SUFFIX = "-onedir"
#: The suffix of an order-mixture vine's label, such as
#: ``vine-folds10-orders``: the mean of the one-direction densities over
#: every order the vine's variables can be drawn in, read off the same fit
#: as the one-direction vine; a density too, never corrected.
ORDERS_SUFFIX = "-orders"
#: The vines a summary may name the paper's (``npcc-summary
#: --paper-vine``), each a density read off the fit of the averaged vine,
#: labeled with its suffix (:data:`ONEDIR_SUFFIX`, :data:`ORDERS_SUFFIX`).
PAPER_VINES: tuple[str, ...] = ("onedir", "orders")
#: The paper's vine where a summary names none: the one-direction vine.
PAPER_VINE = "onedir"
#: The suffix of a refit-averaged vine's label, such as
#: ``vine-folds10-refit``: the averaged vine of a rebuilt cell, read against
#: its one-direction vine in place of the stored one.
REFIT_SUFFIX = "-refit"
#: The replicates S1 runs at every ``d`` whose replicates ``--reps`` does not
#: name; an entry of the chain less a vine density is shown only on those
#: asked for (:func:`_asked_reps`).
S1_REPS: tuple[int, ...] = tuple(range(10))

#: Which vine a row is (column ``vine_kind``, see :func:`_with_vine_kind`):
#: ``onedir`` and ``orders``, the one-direction and order-mixture vines of
#: the training read as the vine, or ``averaged``, that vine itself.
VINE_KINDS: tuple[str, ...] = ("onedir", "orders", "averaged")

#: Each study's reference arm for paired differences, as fixed by the plan:
#: the vine with TabPFN in S1, S2 and S4, and the vine with TimesFM at
#: ``L = 730`` on every native level in S3; the vine is the one-direction
#: one in S1 and S3 and the averaged one in S2 and S4, where the runs hold
#: no other. A reference whose ``vine_kind`` is ``onedir`` reads the
#: paper's vine (:data:`PAPER_VINES`), the one-direction vine unless a
#: summary names another (:func:`_reference`). A table that names its own
#: comparison uses that one instead, such as S2's (:data:`S2_REFERENCE`).
REFERENCES: Mapping[str, Mapping[str, object]] = MappingProxyType(
  {
    "s1": {
      "backend": "tabpfn-quantiles",
      "vine_kind": "onedir",
      "copula_backend": "tabpfn-quantiles",
    },
    "s2": {
      "backend": "tabpfn-quantiles",
      "vine_kind": "averaged",
      "copula_backend": "tabpfn-quantiles",
    },
    "s3": {
      "backend": "timesfm",
      "vine_kind": "onedir",
      "copula_backend": "timesfm",
      "context_length": 730,
      "native_levels": "native",
    },
    "s4": {
      "backend": "tabpfn-quantiles",
      "vine_kind": "averaged",
      "copula_backend": "tabpfn-quantiles",
    },
  }
)

#: Table S1-c's second reference: the chain rule with TabPFN, which each
#: backend's chain is read against, so that every decomposition has a
#: reference of its own; the vine's is the study's (:data:`REFERENCES`).
S1_CHAIN_REFERENCE: Mapping[str, object] = MappingProxyType(
  {"backend": "tabpfn-quantiles", "arm": "chain"}
)

#: The axes of a cell besides the replicate, in the order tables list them.
_CELL_AXES: tuple[str, ...] = (
  "setting",
  "dgp",
  "d",
  "n",
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
)
#: What pairs two arms: one replicate of one DGP, ``d`` and ``n``.
_UNIT: tuple[str, ...] = ("setting", "dgp", "d", "n", "rep")


def paper_suffix(paper_vine: str) -> str:
  """The label suffix of the paper's vine, such as ``-onedir``.

  Parameters
  ----------
  paper_vine : str
      One of :data:`PAPER_VINES`.

  Returns
  -------
  str
      ``-`` and ``paper_vine``.

  Raises
  ------
  ValueError
      If ``paper_vine`` is not one of :data:`PAPER_VINES`.
  """
  if paper_vine not in PAPER_VINES:
    raise ValueError(
      f"paper_vine must be one of {list(PAPER_VINES)}; got {paper_vine!r}"
    )
  return f"-{paper_vine}"


def _reference(study: str, paper_vine: str) -> Mapping[str, object]:
  """``study``'s reference (:data:`REFERENCES`), its vine the paper's."""
  reference = dict(REFERENCES[study])
  if reference.get("vine_kind") == "onedir":
    reference["vine_kind"] = paper_suffix(paper_vine)[1:]
  return reference


def _normalized(decomposition: pd.Series) -> pd.Series:
  """Whether each arm's mass is one: :data:`NORMALIZED` or a vine density."""
  listed = decomposition.astype(str).isin(NORMALIZED).to_numpy(dtype=bool)
  density = _density(decomposition).to_numpy(dtype=bool)
  return pd.Series(listed | density, index=decomposition.index)


def _constant(decomposition: pd.Series) -> pd.Series:
  """Whether each arm is a constant copula, whose mass is exactly one."""
  return pd.Series(
    (decomposition.astype(str) == CONSTANT).to_numpy(dtype=bool),
    index=decomposition.index,
  )


def _paper(decomposition: pd.Series, paper_vine: str) -> pd.Series:
  """Whether each arm is the paper's vine, its label ending in its suffix."""
  ends = decomposition.astype(str).str.endswith(paper_suffix(paper_vine))
  return pd.Series(ends.to_numpy(dtype=bool), index=decomposition.index)


def _density(decomposition: pd.Series) -> pd.Series:
  """Whether each arm is a vine read as a density (:data:`PAPER_VINES`)."""
  ends = decomposition.astype(str).str.endswith(
    tuple(paper_suffix(v) for v in PAPER_VINES)
  )
  return pd.Series(ends.to_numpy(dtype=bool), index=decomposition.index)


def _with_vine_kind(
  scores: pd.DataFrame,
  collected: Collected,
  failed: pd.DataFrame | None = None,
  decomposition: str = "vine",
) -> pd.DataFrame:
  """``scores`` with ``vine_kind``: which of :data:`VINE_KINDS` a row is.

  ``averaged`` is the ``decomposition`` on the cell's own backend, read in
  the training adopted at its ``d`` and part; ``onedir`` is that
  training's one-direction vine, ``<adopted label>-onedir``
  (``vine-onedir`` where the study's own training is read), so a cell that
  also holds another training's one-direction vine still has one
  reference, and ``orders`` its order mixture, ``<adopted label>-orders``.
  Either of a refit in ``failed`` (:func:`_failed_refits`) is of the failed
  rebuild and is no reference. Every other row has none.
  """
  if scores.empty:
    return scores.assign(vine_kind=pd.Series(dtype=object))
  expected = collected.expected_labels()
  parts = (
    scores["part"].astype(str)
    if "part" in scores.columns
    else pd.Series("", index=scores.index)
  )
  read = pd.Series(
    [
      expected.get((part, cell), {}).get(decomposition, decomposition)
      for part, cell in zip(parts, scores["cell"].astype(str), strict=True)
    ],
    index=scores.index,
  )
  label = scores["decomposition"].astype(str)
  own = (scores["copula_backend"] == scores["backend"]).to_numpy(dtype=bool)
  lost = np.zeros(len(scores), dtype=bool)
  if failed is not None and not failed.empty:
    lost = scores["cell"].isin(set(failed["cell"])).to_numpy(dtype=bool)
  kind = np.full(len(scores), None, dtype=object)
  kind[(label == decomposition).to_numpy(dtype=bool) & own] = "averaged"
  for name in PAPER_VINES:
    density = (label == read + paper_suffix(name)).to_numpy(dtype=bool)
    kind[density & own & ~lost] = name
  return scores.assign(vine_kind=kind)


def _present(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
  """The entries of ``columns`` that ``frame`` has, in order."""
  return [c for c in columns if c in frame.columns]


def _arm(frame: pd.DataFrame) -> pd.Series:
  """Each row's arm name; see the module's notes."""
  own = frame["copula_backend"].isin(["none"]) | (
    frame["copula_backend"] == frame["backend"]
  )
  suffix = "-" + frame["copula_backend"].astype(str)
  name = frame["decomposition"].astype(str)
  return pd.Series(name.where(own, name + suffix), index=frame.index)


def full_scores(
  scores: pd.DataFrame, points: int | None = None
) -> pd.DataFrame:
  """Each arm's score at its full mixture size and the full test design.

  Parameters
  ----------
  scores : pandas.DataFrame
      The ``scores`` table of the collected cells.
  points : int or None, default=None
      Read the scores on this many test points, the first of the design,
      instead of the full design's.

  Returns
  -------
  pandas.DataFrame
      The rows at each cell's largest ``n_test``, or at ``points``, and
      each arm's largest ``k``, with an ``arm`` column.
  """
  if scores.empty:
    return scores
  size = scores.groupby("cell")["n_test"].transform("max")
  frame = scores[scores["n_test"] == (size if points is None else points)]
  arm = ["cell", "decomposition", "copula_backend"]
  frame = frame[frame["k"] == frame.groupby(arm)["k"].transform("max")].copy()
  frame["arm"] = _arm(frame)
  return cast("pd.DataFrame", frame.reset_index(drop=True))


def describe(
  frame: pd.DataFrame, by: Sequence[str], value: str = "value"
) -> pd.DataFrame:
  """The mean of ``value`` over units within each group, and its error.

  Parameters
  ----------
  frame : pandas.DataFrame
      One row per unit and group.
  by : sequence of str
      The group columns; those ``frame`` lacks are left out.
  value : str, default="value"
      The column summarized.

  Returns
  -------
  pandas.DataFrame
      The groups with ``units``, ``mean`` and ``se``; ``se`` is ``nan``
      for a group of one unit.
  """
  keys = _present(frame, by)
  if frame.empty:
    return pd.DataFrame(columns=[*keys, "units", "mean", "se"])
  out = cast(
    "pd.DataFrame",
    frame.groupby(keys, as_index=False, dropna=False, sort=True).agg(
      units=(value, "size"), mean=(value, "mean"), sd=(value, "std")
    ),
  )
  out["se"] = out["sd"] / np.sqrt(out["units"])
  return out.drop(columns="sd")


def _with_rules(table: pd.DataFrame) -> pd.DataFrame:
  """``table`` with ``beyond_2se`` and ``clear`` from its ``units``.

  ``beyond_2se`` says whether the mean is more than two standard errors
  from zero, ``clear`` whether its 95% t interval, on ``units - 1``
  degrees of freedom, leaves zero out. At ten units the interval is 2.26
  standard errors wide on each side, at five 2.78, so a mean can be beyond
  two standard errors and not clear. Both are false without an error.
  """
  units = table["units"].to_numpy(dtype=float)
  size = table["mean"].abs()
  quantile = special.stdtrit(units - 1.0, 0.975)
  return table.assign(
    beyond_2se=size > 2.0 * table["se"], clear=size > quantile * table["se"]
  )


def against(
  frame: pd.DataFrame,
  reference: Mapping[str, object],
  on: Sequence[str],
) -> pd.DataFrame:
  """Every row's value less its unit's reference value, as ``diff``.

  Parameters
  ----------
  frame : pandas.DataFrame
      Scores with a ``value`` column.
  reference : mapping of str to object
      The column values that pick the reference rows.
  on : sequence of str
      The columns a row shares with its reference: the unit and the axes
      held fixed in the comparison. Those ``frame`` lacks are left out.

  Returns
  -------
  pandas.DataFrame
      The rows that have a reference, with ``reference`` and ``diff``.
  """
  if frame.empty:
    empty = frame.assign(
      reference=pd.Series(dtype=float), diff=pd.Series(dtype=float)
    )
    return empty
  keys = _present(frame, on)
  mask = pd.Series(True, index=frame.index)
  for column, wanted in reference.items():
    if column in frame.columns:
      mask &= frame[column] == wanted
  ref = frame.loc[mask, [*keys, "value"]].rename(columns={"value": "reference"})
  paired = frame.merge(ref, on=keys, how="inner")
  paired["diff"] = paired["value"] - paired["reference"]
  return paired


def pool(
  frame: pd.DataFrame,
  by: Sequence[str],
  value: str = "diff",
  unit: Sequence[str] = ("rep",),
) -> pd.DataFrame:
  """Average each unit over the cells ``by`` leaves out, then describe.

  Parameters
  ----------
  frame : pandas.DataFrame
      One row per unit and cell.
  by : sequence of str
      The group columns kept.
  value : str, default="diff"
      The column pooled.
  unit : sequence of str, default=("rep",)
      What a unit is, within a group.

  Returns
  -------
  pandas.DataFrame
      :func:`describe` of the per-unit means, with ``cells``, the number of
      unit-cell values pooled into the group.
  """
  keys = _present(frame, by)
  if frame.empty:
    return pd.DataFrame(columns=[*keys, "units", "mean", "se", "cells"])
  per_unit = cast(
    "pd.DataFrame",
    frame.groupby([*keys, *unit], as_index=False, dropna=False).agg(
      value=(value, "mean"), cells=(value, "size")
    ),
  )
  out = describe(per_unit, keys)
  cells = per_unit.groupby(keys, as_index=False, dropna=False)["cells"].sum()
  return out.merge(cells, on=keys, how="left")


def _pairing(*extra: str) -> list[str]:
  """The unit, the metric and the test size, plus ``extra`` held fixed."""
  return [*_UNIT, "metric", "n_test", *extra]


def _gain(scores: pd.DataFrame) -> pd.DataFrame:
  """``gain``: the independence copula's divergence less each arm's."""
  fixed = _pairing("backend", "pit_folds", "context_length", "native_levels")
  paired = against(scores, {"decomposition": INDEPENDENCE}, fixed)
  paired = paired[paired["decomposition"] != INDEPENDENCE].copy()
  paired["gain"] = -paired["diff"]
  return cast("pd.DataFrame", paired)


def _chain_minus_vine(scores: pd.DataFrame) -> pd.DataFrame:
  """``diff``: each chain's divergence less the vine's on its backends."""
  fixed = _pairing(
    "backend", "pit_folds", "context_length", "native_levels", "copula_backend"
  )
  pair = scores[scores["decomposition"].isin(["chain", "vine"])]
  paired = against(pair, {"decomposition": "vine"}, fixed)
  return cast("pd.DataFrame", paired[paired["decomposition"] == "chain"])


def _margin_kl(scores: pd.DataFrame) -> pd.DataFrame:
  """The margins' divergence, summed over the variables, per cell.

  The independence copula's joint log ratio is the margins' log-density
  less the truth's, and its copula log ratio is minus the true copula's,
  so the difference of its two divergences is the mean over the test points
  of the true marginal log-densities less the fitted ones: the sum over the
  variables of each margin's divergence from the true margin.
  """
  indep = scores[scores["decomposition"] == INDEPENDENCE]
  keys = [*_present(indep, ("cell", *_CELL_AXES, "rep")), "n_test"]
  # A groupby keeps the iid cells' missing forecasting axes without the
  # Cartesian product of the keys a pivot table builds when told to keep them.
  wide = (
    indep.groupby([*keys, "metric"], dropna=False)["value"]
    .mean()
    .unstack("metric")
    .reset_index()
  )
  if "kl" not in wide or "copula_kl" not in wide:
    return pd.DataFrame(columns=[*keys, "value"])
  wide["value"] = wide["kl"] - wide["copula_kl"]
  return cast("pd.DataFrame", wide.drop(columns=["kl", "copula_kl"]))


def _with_bounds(frame: pd.DataFrame) -> pd.DataFrame:
  """``lo`` and ``hi``: the mean less and plus two standard errors."""
  frame = frame.copy()
  frame["lo"] = frame["mean"] - 2.0 * frame["se"]
  frame["hi"] = frame["mean"] + 2.0 * frame["se"]
  return frame


_ARM_BY: tuple[str, ...] = (
  "dgp",
  "d",
  "n",
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
  "arm",
  "decomposition",
  "copula_backend",
  "metric",
)


def cell_costs(collected: Collected) -> pd.DataFrame:
  """Each finished cell's wall time and peak memory, from its timing rows.

  Parameters
  ----------
  collected : Collected
      The cells.

  Returns
  -------
  pandas.DataFrame
      One row per cell: its axes, ``seconds`` summed over the steps of its
      own run, ``gpu_peak_mb`` and ``rss_peak_mb``, the largest over them,
      ``device_name``, every device they ran on, and ``added_seconds``,
      summed over the steps of the arms added to it later (0 where none
      was). An added arm runs in another job, often on another device, so
      its steps are kept out of the run's wall time and devices.
  """
  timing = collected.tables.get("timing", pd.DataFrame())
  if timing.empty:
    return pd.DataFrame()
  keys = _present(timing, ("cell", "part", *_CELL_AXES, "rep"))
  added = _added_rows(collected, timing)
  out = cast(
    "pd.DataFrame",
    timing[~added]
    .groupby(keys, as_index=False, dropna=False)
    .agg(
      seconds=("seconds", "sum"),
      gpu_peak_mb=("gpu_peak_alloc_mb", "max"),
      rss_peak_mb=("rss_mb", "max"),
      device_name=(
        "device_name",
        lambda s: "+".join(sorted({str(v) for v in s})),
      ),
    ),
  )
  extra = timing[added].groupby("cell")["seconds"].sum()
  out["added_seconds"] = out["cell"].map(extra).fillna(0.0)
  return out


def _added_rows(collected: Collected, timing: pd.DataFrame) -> pd.Series:
  """Which timing rows belong to an arm added to its cell after the run.

  A cell's ``arms`` table marks such an arm ``added``; its timing rows carry
  the arm's label as their ``decomposition``.
  """
  arms = collected.tables.get("arms", pd.DataFrame())
  none = pd.Series(False, index=timing.index)
  if arms.empty or "added" not in arms.columns or "decomposition" not in timing:
    return none
  flag = arms["added"].astype(str).str.lower() == "true"
  marked = set(
    zip(
      arms.loc[flag, "cell"].astype(str),
      arms.loc[flag, "decomposition"].astype(str),
      strict=True,
    )
  )
  if not marked:
    return none
  pairs = zip(
    timing["cell"].astype(str), timing["decomposition"].astype(str), strict=True
  )
  return pd.Series([pair in marked for pair in pairs], index=timing.index)


#: A mass is reported for an arm in a cell only if at least this share of its
#: replicates pass the ESS rule, as the mean over those that do (E12's rule).
MIN_REPORTED_SHARE = 0.8


def mass_tables(
  collected: Collected, scores: pd.DataFrame
) -> dict[str, pd.DataFrame]:
  """Each fitted copula's mass, and the divergences corrected by it.

  Parameters
  ----------
  collected : Collected
      The cells of one part, with their ``pointwise`` tables.
  scores : pandas.DataFrame
      :func:`full_scores` of the cells.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``mass_units``: per replicate, arm and member (or ``"mixture"``),
      :func:`~npcc.experiments.summary.collect.pointwise_masses`' row,
      with ``cv_estimable`` and ``control_ok``, whether its control passes
      the ESS rule.
      ``mass``: per cell, arm and member, ``units``, ``estimable`` (how many
      pass the ESS rule), ``cv_estimable`` (how many pass it with their
      control, the cell's chain mixture on the same copula backend, also
      passing it), the median ESS share, and the mean and error of the
      plain estimate over the estimable replicates (``mean``, ``se``) and
      of the control-variate one over those estimable with their control
      (``mean_cv``, ``se_cv``), each ``nan`` unless at least
      :data:`MIN_REPORTED_SHARE` of the replicates count.
      The plain mean is skewed low on a design of a few thousand points;
      ``mass_side`` sets it beside the chain's, whose mass is one: per
      cell, each arm's full-mixture mass, plain (column ``<arm>``) and
      controlled (``<arm>_cv``).
      ``corrected``: the full-mixture scores with ``value`` replaced by
      ``value + log(mass)`` -- the divergence of the renormalized density
      -- every arm by its own plain mass, on the replicates where it is
      estimable; a chain's plain mass shares its sampling error with a
      vine's, so their difference is read with both corrected. A
      one-direction or order-mixture vine (:data:`PAPER_VINES`) is never
      corrected and keeps its ``value`` on every replicate.
      ``corrected_cv``: the same with the control-variate mass, on the
      replicates whose control passes the ESS rule, an arm in
      :data:`NORMALIZED` or either vine density as scored (its mass is
      one) and every other arm
      only where its own mass is also estimable. Empty without pointwise
      tables.
  """
  masses = pointwise_masses(collected)
  cells = collected.tables.get("cells", pd.DataFrame())
  if masses.empty or cells.empty:
    return {}
  axes = [*_present(cells, ("cell", *_CELL_AXES)), "rep"]
  units = masses.merge(cells[axes], on="cell", how="inner")
  units["arm"] = _arm(units)
  units["control_ok"] = _control_passes(units)
  units["cv_estimable"] = units["estimable"] & units["control_ok"]
  units["ok_mass"] = units["mass"].where(units["estimable"])
  units["ok_mass_cv"] = units["mass_cv"].where(units["cv_estimable"])
  by = [*_present(units, _CELL_AXES[1:]), "arm", "member"]
  table = cast(
    "pd.DataFrame",
    units.groupby(by, as_index=False, dropna=False, sort=True).agg(
      units=("mass", "size"),
      estimable=("estimable", "sum"),
      cv_estimable=("cv_estimable", "sum"),
      ess_share=("ess_share", "median"),
      mean=("ok_mass", "mean"),
      sd=("ok_mass", "std"),
      mean_cv=("ok_mass_cv", "mean"),
      sd_cv=("ok_mass_cv", "std"),
    ),
  )
  table["se"] = table["sd"] / np.sqrt(table["estimable"])
  table["se_cv"] = table["sd_cv"] / np.sqrt(table["cv_estimable"])
  table = table.drop(columns=["sd", "sd_cv"])
  floor = MIN_REPORTED_SHARE * table["units"]
  table.loc[table["estimable"] < floor, ["mean", "se"]] = math.nan
  table.loc[table["cv_estimable"] < floor, ["mean_cv", "se_cv"]] = math.nan
  units = units.drop(columns=["ok_mass", "ok_mass_cv"])
  return {
    "mass_units": units,
    "mass": table,
    "mass_side": _mass_side(table),
    **_corrections(scores, units),
  }


def _corrections(
  scores: pd.DataFrame, units: pd.DataFrame
) -> dict[str, pd.DataFrame]:
  """``scores`` on the densities renormalized by each mass.

  ``units`` is :func:`mass_tables`' ``mass_units``; the returned
  ``corrected`` and ``corrected_cv`` are as there. The mass is the
  density's, whatever test points ``scores`` averages over.
  """
  mixture = units[units["member"] == "mixture"].assign(
    ok_mass=lambda f: f["mass"].where(f["estimable"]),
    ok_mass_cv=lambda f: f["mass_cv"].where(f["cv_estimable"]),
  )
  on = ["cell", "decomposition", "copula_backend"]
  # A constant copula has no mass row: it joins as scored.
  plain = scores.merge(
    mixture[[*on, "ok_mass"]], on=on, how="left", indicator="held"
  )
  density = _density(plain["decomposition"]) & (plain["held"] == "both")
  constant = _constant(plain["decomposition"])
  plain = plain[constant | density | plain["ok_mass"].notna()].copy()
  exact = _density(plain["decomposition"]) | _constant(plain["decomposition"])
  plain["value"] = plain["value"] + np.log(plain["ok_mass"].where(~exact, 1.0))
  plain = plain.drop(columns="held")
  controlled = scores.merge(
    mixture[[*on, "ok_mass_cv", "control_ok"]], on=on, how="left"
  )
  normalized = _normalized(controlled["decomposition"])
  keep = _constant(controlled["decomposition"]) | (
    controlled["control_ok"].eq(True)
    & (normalized | controlled["ok_mass_cv"].notna())
  )
  controlled = controlled[keep].copy()
  factor = controlled["ok_mass_cv"].where(~normalized[keep], 1.0)
  controlled["value"] = controlled["value"] + np.log(factor)
  return {
    "corrected": cast("pd.DataFrame", plain.drop(columns="ok_mass")),
    "corrected_cv": cast(
      "pd.DataFrame", controlled.drop(columns=["ok_mass_cv", "control_ok"])
    ),
  }


def _control_passes(units: pd.DataFrame) -> pd.Series:
  """Whether each row's control passes the ESS rule.

  The control of a mass is the cell's chain mixture on the same copula
  backend, and for the independence copula the cell's first chain, as in
  :func:`~npcc.experiments.summary.collect.pointwise_masses`. A
  control-variate correction uses the control's mean, so a replicate whose
  control fails the rule has no control-variate mass, and an arm without a
  control has none either.
  """
  keys = _present(units, ("part", "cell"))
  chains = units[
    (units["decomposition"] == "chain") & (units["member"] == "mixture")
  ].sort_values([*keys, "copula_backend"])
  own = chains[[*keys, "copula_backend", "estimable"]].rename(
    columns={"estimable": "own"}
  )
  first = chains.drop_duplicates(keys)[[*keys, "estimable"]].rename(
    columns={"estimable": "first"}
  )
  frame = (
    units[[*keys, "copula_backend", "decomposition"]]
    .merge(own, on=[*keys, "copula_backend"], how="left")
    .merge(first, on=keys, how="left")
  )
  passes = frame["own"].where(
    frame["decomposition"] != INDEPENDENCE, frame["first"]
  )
  return pd.Series(passes.eq(True).to_numpy(), index=units.index)


def mass_reporting(mass: pd.DataFrame) -> pd.DataFrame:
  """Which full mixtures' masses are reported, and on how many replicates.

  Parameters
  ----------
  mass : pandas.DataFrame
      :func:`mass_tables`' ``mass``.

  Returns
  -------
  pandas.DataFrame
      One row per cell's axes (DGP, ``d``, ``n``, backend and the rest it
      has), and for each arm with a mass: ``<arm>_units``, the replicates
      with one, ``<arm>_estimable``, those passing the ESS rule,
      ``<arm>_reported``, whether at least :data:`MIN_REPORTED_SHARE` of
      them do, so that the arm's plain mass and the plain-corrected
      divergences are given, and ``<arm>_cv_estimable`` and
      ``<arm>_cv_reported``, the same for the control-variate mass, which
      needs the arm and its control, the chain, both to pass: for the vine,
      the replicates where the chain and the vine pass. Empty without
      masses.
  """
  if mass.empty:
    return pd.DataFrame()
  mixture = mass[mass["member"] == "mixture"].copy()
  floor = MIN_REPORTED_SHARE * mixture["units"]
  mixture["reported"] = mixture["estimable"] >= floor
  mixture["cv_reported"] = mixture["cv_estimable"] >= floor
  quantities = ("units", "estimable", "reported", "cv_estimable", "cv_reported")
  axes = _present(mixture, _CELL_AXES[1:])
  wide = mixture.pivot_table(
    index=axes,
    columns="arm",
    values=list(quantities),
    aggfunc="first",
  )
  arms = sorted({arm for _, arm in wide.columns})
  columns = [(q, arm) for arm in arms for q in quantities]
  wide = wide.reindex(columns=columns)
  wide.columns = [f"{arm}_{q}" for q, arm in columns]
  return cast("pd.DataFrame", wide.reset_index())


def _mass_side(table: pd.DataFrame) -> pd.DataFrame:
  """The full mixtures' masses side by side, one row per cell.

  The chain is normalized, so its plain mass shows how far the skewed
  importance ratios pull the plain mean below one on that design; the
  independence copula's is the same check with a mass of exactly one.
  """
  mixture = table[table["member"] == "mixture"]
  if mixture.empty:
    return pd.DataFrame()
  keys = [c for c in mixture.columns if c in _CELL_AXES]
  plain = mixture.groupby([*keys, "arm"], dropna=False)["mean"].first()
  controlled = mixture.groupby([*keys, "arm"], dropna=False)["mean_cv"].first()
  wide = pd.concat(
    [
      plain.unstack("arm"),
      controlled.unstack("arm").add_suffix("_cv"),
    ],
    axis=1,
  )
  units = mixture.groupby(keys, dropna=False)["units"].max().rename("units")
  return wide.join(units).reset_index()


def _reported(
  corrected: pd.DataFrame, raw: pd.DataFrame, by: Sequence[str]
) -> pd.DataFrame:
  """A corrected table, ``nan`` where too few replicates have a mass.

  ``raw`` is the same table on every replicate; an entry is kept where at
  least :data:`MIN_REPORTED_SHARE` of its replicates are corrected.
  """
  keys = _present(raw, by)
  counts = raw[[*keys, "units"]].rename(columns={"units": "all_units"})
  out = corrected.merge(counts, on=keys, how="right")
  out["units"] = out["units"].fillna(0).astype(int)
  shy = out["units"] < MIN_REPORTED_SHARE * out["all_units"]
  out.loc[shy, ["mean", "se"]] = math.nan
  return out


#: The versions of a divergence: as scored, and on the density renormalized
#: by the plain or the control-variate mass, with the :func:`mass_tables`
#: table each is read from.
_MASS_VERSIONS: tuple[tuple[str, str | None], ...] = (
  ("raw", None),
  ("plain", "corrected"),
  ("cv", "corrected_cv"),
)


def _with_mass_columns(
  table: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  by: Sequence[str],
) -> pd.DataFrame:
  """``table`` with each entry's divergence on its renormalized density.

  ``cv_units``, ``cv_mean`` and ``cv_se``, by the control-variate mass:
  the mean over the replicates where :func:`mass_tables`' ``corrected_cv``
  has the arm, ``nan`` where they are fewer than
  :data:`MIN_REPORTED_SHARE` of the entry's ``units``. An arm in
  :data:`NORMALIZED` reads as its raw divergence on those replicates.
  """
  if "corrected_cv" not in masses:
    return table
  keys = _present(table, by)
  corrected = describe(masses["corrected_cv"], keys)
  part = _reported(corrected, table[[*keys, "units"]], keys)
  part = part[[*keys, "units", "mean", "se"]].rename(
    columns={c: f"cv_{c}" for c in ("units", "mean", "se")}
  )
  return table.merge(part, on=keys, how="left")


def _withhold(table: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
  """A table by ``version``, ``nan`` where a corrected entry is too thin.

  ``all_units`` is the raw entry's ``units`` within the same ``keys``; a
  corrected entry with fewer than :data:`MIN_REPORTED_SHARE` of them has
  its ``mean`` and ``se`` withheld, as in every mass-corrected table.
  """
  columns = _present(table, keys)
  raw = table[table["version"] == "raw"][[*columns, "units"]]
  out = table.merge(
    raw.rename(columns={"units": "all_units"}), on=columns, how="left"
  )
  shy = (out["version"] != "raw") & (
    out["units"] < MIN_REPORTED_SHARE * out["all_units"]
  )
  out.loc[shy, ["mean", "se"]] = math.nan
  return out


def _chain_vine_versions(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  by: Sequence[str],
) -> dict[str, pd.DataFrame]:
  """Chain less vine raw, and on the densities renormalized by each mass.

  Each replicate's divergences are corrected before the difference is
  taken and averaged, and only replicates whose two masses are estimable
  enter a corrected entry.
  """
  raw = describe(_chain_minus_vine(scores), by, "diff")
  out = {"raw": raw}
  for name in ("corrected", "corrected_cv"):
    if name in masses:
      diff = describe(_chain_minus_vine(masses[name]), by, "diff")
      out[name] = _reported(diff, raw, by)
  return out


#: What each version of :func:`_chain_vine_versions` adds to its file's name.
_VERSION_NAMES: Mapping[str, str] = MappingProxyType(
  {
    "raw": "",
    "corrected": "_mass_corrected",
    "corrected_cv": "_mass_cv_corrected",
  }
)


def _stored_vine_tables(
  name: str,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  by: Sequence[str],
) -> dict[str, pd.DataFrame]:
  """Chain less the runs' averaged vine, each version under its file's name.

  ``name`` is the raw table's; the versions are
  :func:`_chain_vine_versions`'. The averaged vine is not normalized, which
  is what the corrected ones are for.
  """
  versions = _chain_vine_versions(scores, masses, by)
  return {
    f"{name}{_VERSION_NAMES[version]}": table
    for version, table in versions.items()
  }


#: The entries of the chain less a vine density, ``vine`` its label.
_DENSITY_BY: tuple[str, ...] = ("dgp", "d", "n", "backend", "metric", "vine")


def _asked_reps(
  reps: Mapping[int | None, Collection[int]] | None, d: int
) -> frozenset[int]:
  """The replicates S1 asks for at ``d``.

  ``reps`` is ``--reps``: the replicates by ``d``, ``None`` those of every
  ``d``. Where it says nothing, they are :data:`S1_REPS`.
  """
  given = [kept for at, kept in (reps or {}).items() if at in (None, d)]
  first, *others = given or [S1_REPS]
  return frozenset(first).intersection(*others)


def _on_asked_reps(
  table: pd.DataFrame,
  paired: pd.DataFrame,
  by: Sequence[str],
  asked: Callable[[int], Collection[int]],
) -> pd.DataFrame:
  """``table`` with ``reps`` and ``complete``, a partial entry withheld.

  ``table`` is :func:`describe`'s of ``paired`` by ``by``. ``reps`` names
  the replicates an entry holds, and ``complete`` says whether they are
  those ``asked`` gives for its ``d``, each of them and no other; ``mean``
  and ``se`` are blank elsewhere, so a partial entry cannot read as a
  finished one.
  """
  if paired.empty:
    return table.assign(reps="", complete=False)
  keys = _present(paired, by)
  held = paired.groupby(keys, dropna=False)["rep"]
  reps = held.agg(lambda r: _rep_ranges(r.astype(int).tolist())).rename("reps")
  table = table.merge(reps.reset_index(), on=keys, how="left")
  complete = np.array(
    [
      got == _rep_ranges(asked(int(d)))
      for got, d in zip(table["reps"], table["d"], strict=True)
    ],
    dtype=bool,
  )
  table.loc[~complete, ["mean", "se"]] = math.nan
  return table.assign(complete=complete)


def chain_vine_densities(
  scores: pd.DataFrame,
  by: Sequence[str] = _DENSITY_BY,
  asked: Callable[[int], Collection[int]] | None = None,
) -> pd.DataFrame:
  """The chain less each vine density of its cell, paired within a replicate.

  The densities are the one-direction vine and the order mixture
  (:data:`PAPER_VINES`) of the training read as the vine. Both integrate to
  one, as the chain does, so every arm is read as scored and no version is
  corrected for mass.

  Parameters
  ----------
  scores : pandas.DataFrame
      :func:`full_scores` of the cells, with ``vine_kind``
      (:func:`_with_vine_kind`).
  by : sequence of str
      The entries, ``vine`` among them. The default is S1's and S2's.
  asked : callable or None, default=None
      The replicates an entry must hold, from its ``d``. ``None`` shows
      every entry on the units it has.

  Returns
  -------
  pandas.DataFrame
      By ``by``, with ``vine`` the density's label, such as
      ``vine-folds10-orders``: ``units``, ``mean`` and ``se`` of the
      chain's divergence less the vine's, so that a negative value says
      the chain is the closer to the truth, ``beyond_2se`` and ``clear``
      (:func:`_with_rules`). With ``asked``, then ``reps`` and
      ``complete``, the ``mean`` and ``se`` of an entry that is not
      complete withheld and both rules false. Empty where no cell holds a
      density.
  """
  keys = _present(scores, _pairing(*_ARM_PAIRING))
  chain = scores.loc[scores["decomposition"] == "chain", [*keys, "value"]]
  density = scores["vine_kind"].isin(PAPER_VINES).to_numpy(dtype=bool)
  paired = scores[density].merge(
    chain.rename(columns={"value": "chain"}),
    on=keys,
    how="inner",
    validate="many_to_one",
  )
  paired = paired.assign(
    diff=paired["chain"] - paired["value"], vine=paired["decomposition"]
  )
  table = describe(paired, by, "diff")
  if asked is None:
    return _with_rules(table)
  held = _on_asked_reps(table, paired, by, asked)
  ruled = _with_rules(held.drop(columns=["reps", "complete"]))
  return ruled.assign(reps=held["reps"], complete=held["complete"])


def _chain_vine(
  scores: pd.DataFrame,
  paper_vine: str,
  by: Sequence[str] = _DENSITY_BY,
  asked: Callable[[int], Collection[int]] | None = None,
) -> dict[str, pd.DataFrame]:
  """``chain_vine_densities`` and ``chain_vine``, its rows of the paper's vine.

  Each is left out where no cell holds a vine it reads, so neither ever
  stands on another vine. ``by`` and ``asked`` are
  :func:`chain_vine_densities`'.
  """
  densities = chain_vine_densities(scores, by, asked)
  paper = densities[_paper(densities["vine"], paper_vine)]
  tables = {
    "chain_vine_densities": densities,
    "chain_vine": paper.reset_index(drop=True),
  }
  return {name: table for name, table in tables.items() if not table.empty}


def s1_tables(
  collected: Collected,
  *,
  s2: Mapping[str, pd.DataFrame] | None = None,
  paper_vine: str = PAPER_VINE,
  reps: Mapping[int | None, Collection[int]] | None = None,
  cpu_rule: CpuRule | None = None,
) -> dict[str, pd.DataFrame]:
  """S1, the conditional i.i.d. study: Figure S1-a and Tables S1-b to S1-d.

  Every table that reads the one-direction vine as the paper's reads the
  vine ``paper_vine`` names instead, under the same file names:
  ``chain_vine``, the ``paper_vine`` tables of S1-b, Table S1-c's
  reference, Table S1-d's role ``onedir`` (then ``orders``) and the
  controls of S1-b and S1-d. Every other vine read stays an arm of its own.

  Parameters
  ----------
  collected : Collected
      S1's cells.
  s2 : mapping of str to pandas.DataFrame, or None, default=None
      S2's summary tables by name, for the controls: its
      ``table_s2_constant`` for Table S1-d's, its ``chain_vine_densities``
      for ``chain_vine``'s and, for the check without the clipped points,
      its ``table_s2_unclipped``. ``None`` writes no control.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.
  reps : mapping of int or None to collection of int, or None, default=None
      The replicates asked for, by ``d``, ``None`` those of every ``d``, as
      ``--reps`` reads them; :data:`S1_REPS` where it says nothing. An
      entry of the chain less a vine density is complete, and shown, on
      exactly those.
  cpu_rule : CpuRule or None, default=None
      The cells whose vine was fitted with another CPU count, for
      ``table_s1_cpu_rule``; ``None`` writes no such table.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``figure_s1a``: each arm's divergence by DGP, ``d``, ``n`` and backend,
      with ``lo`` and ``hi`` at two standard errors -- every cell, so it is
      also the supplement's full table, and the copula versions are its
      ``copula_kl`` rows; where the cells hold pointwise tables, with
      each arm's divergence on its density renormalized by the
      control-variate mass beside it (``cv_units``, ``cv_mean``,
      ``cv_se``), withheld as in the mass tables and raw for an arm in
      :data:`NORMALIZED`.
      ``chain_vine_densities``: chain less each vine density the cells
      hold, paired, by DGP, ``d``, ``n``, backend, metric and ``vine``, the
      density's label (:func:`chain_vine_densities`), with ``reps`` and
      ``complete``, whether they are exactly the replicates asked for;
      ``mean`` and ``se`` are withheld otherwise. ``chain_vine``: its rows
      of the paper's vine; left out where no cell holds that vine.
      ``table_s1b_stored_vine``:
      chain less the averaged vine the runs stored, alike.
      ``table_s1c``: each arm less the reference
      (:data:`REFERENCES`: the one-direction vine with TabPFN), paired, by
      backend, decomposition and ``d``,
      per DGP pooled over ``n`` and, as ``dgp = "all"``, pooled over DGPs
      and ``n``, with ``reference`` ``onedir`` (``orders`` where the
      order mixture is the paper's vine); then each backend's chain
      less the chain with TabPFN (:data:`S1_CHAIN_REFERENCE`), pooled
      alike, with ``reference`` ``chain``. ``table_s1c_n``: the same at
      each ``n``, pooled over DGPs as ``dgp = "all"``; a file of its own,
      since a reader of ``table_s1c`` tells its references apart by every
      column it does not know. ``paper_vine_missing``: the cells that hold
      a vine density but not the paper's vine
      (:func:`paper_vine_missing`), which every table of the paper's vine
      leaves out. ``table_s1c_gain``: the gain over independence on the same
      margins, pooled alike. ``s1_margin_kl``: the margins' divergence,
      summed over the variables, by DGP, ``d``, ``n`` and backend, and as
      ``dgp = "all"`` pooled over DGPs and ``n``. ``mass`` and
      ``mass_units``: see :func:`mass_tables`; ``mass_reporting``: see
      :func:`mass_reporting`; ``table_s1b_stored_vine_mass_corrected``
      and ``table_s1b_stored_vine_mass_cv_corrected``: chain less the
      stored averaged vine after each replicate's mixtures are renormalized
      by their plain or control-variate mass, which the paper's vine, a
      density, has no use for. ``s1_copula_per_term``: the copula rows of
      ``figure_s1a`` with the divergence per pair-copula edge,
      ``d (d - 1) / 2`` of them, and per chain factor, ``d - 1``, for
      every arm, and ``per_term``, the vine's per edge and the chain's per
      factor. ``s1_high_d``: for ``d >= 10``, by DGP, ``d``, ``n``, backend
      and metric, each arm's divergence beside independence's, and its
      paired gain over independence on ``gain_units`` replicates, with
      ``gain_lo`` and ``gain_hi`` at two standard errors over them.
      Where the cells hold the paper's vine, the one ``paper_vine`` names
      (``arm``): ``table_s1b_paper_vine``, chain less the paper's vine,
      both normalized and read as scored, paired, by DGP, ``d``, ``n``,
      backend and metric, with ``reps`` and ``complete`` as in
      ``chain_vine_densities``; ``mean`` and ``se`` are withheld where not
      complete.
      ``table_s1b_paper_vine_averaged``: the paper's vine less the averaged
      vine, raw and with the averaged vine corrected by its
      control-variate mass (``version`` ``raw`` or ``cv``), withheld as in
      the mass tables; a cell holding a refit-averaged vine
      (:data:`REFIT_SUFFIX`) is read against it, never against its stored
      vine, ``rebuilt`` counting those units. A cell whose rebuild failed
      its check has none of the rebuild's arms (:attr:`Collected.dropped`)
      and is counted in both tables as ``refit_failed``.
      ``table_s1_paper_vine_averaged_cv`` and
      ``table_s1_paper_vine_averaged_cv_pooled``: the corrected comparison
      by entry and pooled by backend and ``d``, see
      :func:`onedir_cv_tables`.
      ``table_s1d``, Table S1-d, each constant copula less the chain, the
      one-direction vine and the averaged vine, then the independence
      copula (and recal where held) less the chain and less the paper's
      vine at every ``d`` (:func:`constant_table`); with ``s2``,
      ``table_s1d_s2``, its difference from S2's at S2's ``d`` and ``n``
      (:func:`s2_control`), and ``table_s1b_s2``, ``chain_vine``'s
      (:func:`s2_vine_control`).
      ``table_s1_unclipped``: every comparison above of the joint
      divergence again, without each cell's test points that have a
      fitted transform outside ``[CLIP_EPS, 1 - CLIP_EPS]``, the same
      points for every arm (:func:`unclipped_scores`), its rows under
      ``table``, the table they repeat, and ``table_s1_vines``' differences
      from the paper's vine (:func:`s1_vine_differences`).
      ``s1_clip_share``: the share of those points, fitted and true, by
      ``d`` and margin backend (:func:`clip_share`). ``table_s1_vines``: the
      averaged vine, both vine densities and the chain side by side
      (:func:`vine_versions`).
      ``table_s1_cpu_rule``, with ``cpu_rule``: every comparison above that
      ``clear`` judges and that reads a vine of its cells, as stored and
      with those vines moved (:func:`cpu_rule_table`), with ``points``
      ``all`` or, for ``table_s1_unclipped``'s rows, ``unclipped``.
      ``table_s1_test_points`` and ``table_s1_test_points_entries``, where
      the cells are scored on fewer test points too: whether the verdicts
      on the chain, the paper's vine and the constant copulas are the same
      there (:func:`fewer_points_tables`).
      A refit-averaged vine (:data:`REFIT_SUFFIX`) is a rebuild's check,
      held by the rebuilt cells alone: it is no row of any table with an
      ``arm`` column, and enters only as the averaged side of the
      ``paper_vine_averaged`` tables in a rebuilt cell.

  Raises
  ------
  ValueError
      If ``cpu_rule`` names a cell the tables do not read, or one whose
      vine was refitted; or if the cells do not share one test design.
  """
  scores, failed = _s1_scores(collected)
  if scores.empty:
    return {}
  by_points = s1_scores_by_points(collected)
  _warn_unheld("S1", scores, paper_vine)
  out = {"figure_s1a": _with_bounds(describe(scores, _ARM_BY))}
  missing = paper_vine_missing("S1", scores, paper_vine)
  if not missing.empty:
    out["paper_vine_missing"] = missing
  masses = mass_tables(collected, scores)
  if masses:
    out["figure_s1a"] = _with_mass_columns(out["figure_s1a"], masses, _ARM_BY)
    out["mass"] = masses["mass"]
    out["mass_units"] = masses["mass_units"]
    out["mass_side"] = masses["mass_side"]
    out["mass_reporting"] = s1_mass_reporting(masses["mass"])
  out.update(_s1_comparisons(scores, masses, failed, paper_vine, reps))
  out.update(fewer_points_tables(by_points, out, paper_vine, reps))
  out.update(
    _unclipped("s1", collected, scores, masses, failed, paper_vine, reps)
  )
  if s2 is not None and "table_s1d" in out:
    out["table_s1d_s2"] = s2_control(
      out["table_s1d"], s2.get("table_s2_constant", pd.DataFrame())
    )
  if s2 is not None and "chain_vine" in out and "chain_vine_densities" in s2:
    out["table_s1b_s2"] = s2_vine_control(
      out["chain_vine"], s2["chain_vine_densities"]
    )
  if s2 is not None:
    out["table_s1_unclipped"] = _with_unclipped_controls(
      out["table_s1_unclipped"], s2.get("table_s2_unclipped", pd.DataFrame())
    )
  out["s1_copula_per_term"] = _copula_per_term(out["figure_s1a"])
  out["s1_high_d"] = _high_d(out["figure_s1a"], scores)
  margin = _margin_kl(scores)
  out["s1_margin_kl"] = pd.concat(
    [
      describe(margin, ("dgp", "d", "n", "backend")),
      pool(margin, ("d", "backend"), "value").assign(dgp="all"),
    ],
    ignore_index=True,
  )
  out["table_s1_vines"] = vine_versions(
    scores, masses, ("backend", "d", "metric"), paper_vine
  )
  if cpu_rule is not None:
    out["table_s1_cpu_rule"] = _s1_cpu_rule(
      collected, scores, masses, cpu_rule, paper_vine, reps
    )
  top = _top(collected.tables.get("scores", pd.DataFrame()))
  out["table_s4b_s1"] = averaging_gain(
    _with_vine_kind(top, collected), paper_vine
  )
  return {name: _without_refits(frame) for name, frame in out.items()}


def _s1_scores(
  collected: Collected, points: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """S1's full scores, each with its ``vine_kind``, and its failed rebuilds.

  Both empty without scores. ``points`` is :func:`full_scores`'.
  """
  scores = full_scores(collected.tables.get("scores", pd.DataFrame()), points)
  if scores.empty:
    return scores, pd.DataFrame()
  failed = _failed_refits(collected, scores)
  return _with_vine_kind(scores, collected, failed), failed


def s1_masses(collected: Collected) -> pd.DataFrame:
  """S1's ``mass`` table alone, as :func:`s1_tables` writes it.

  Parameters
  ----------
  collected : Collected
      S1's cells.

  Returns
  -------
  pandas.DataFrame
      :func:`mass_tables`' ``mass``; empty without scores or masses.
  """
  scores, _ = _s1_scores(collected)
  if scores.empty:
    return pd.DataFrame()
  masses = mass_tables(collected, scores)
  return masses["mass"] if masses else pd.DataFrame()


def s1_mass_reporting(mass: pd.DataFrame) -> pd.DataFrame:
  """S1's ``mass_reporting``: :func:`mass_reporting` of its ``mass`` table.

  Parameters
  ----------
  mass : pandas.DataFrame
      :func:`s1_masses`' table, of any set of S1's cells.

  Returns
  -------
  pandas.DataFrame
      :func:`mass_reporting`'s table, without the refit-averaged vines
      (:data:`REFIT_SUFFIX`), which are a rebuild's check.
  """
  return mass_reporting(_without_refits(mass))


def _without_refits(frame: pd.DataFrame) -> pd.DataFrame:
  """``frame`` without the rows whose ``arm`` is a refit-averaged vine."""
  if "arm" not in frame.columns:
    return frame
  refit = frame["arm"].astype(str).str.endswith(REFIT_SUFFIX)
  if not refit.any():
    return frame
  return cast("pd.DataFrame", frame[~refit].reset_index(drop=True))


#: The mixture sizes of the averaging gain in S1's own cells: S1 stores
#: five members of each arm.
GAIN_SIZES: tuple[int, ...] = (1, 2, 3, 4, 5)


def averaging_gain(
  scores: pd.DataFrame, paper_vine: str = PAPER_VINE
) -> pd.DataFrame:
  """What averaging the stored members gains, for the chain and the vine.

  Read as Figure S4-b reads its curve: each arm's divergence at mixture
  size ``k``, the mixture of its first ``k`` stored members in their
  stored order, on the full test design. The arms are the chain and the
  paper's vine on the cell's own backend (``vine_kind``, see
  :func:`_with_vine_kind`): a member of the one-direction vine is its own
  one-direction density, and a member of the order mixture the mean of
  its structure's one-direction densities over every order.

  Parameters
  ----------
  scores : pandas.DataFrame
      The cells' scores at every mixture size on the full test design
      (:func:`_top`), with ``vine_kind``.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      One row per DGP, ``d``, ``n``, backend and arm (its label, such as
      ``vine-folds10-onedir``): ``units``, the replicates; for each metric
      ``m`` (``kl``, ``copula_kl``) and each ``k`` of :data:`GAIN_SIZES`,
      ``m_k<k>``, the mean over the replicates; ``m_k1_k5`` and
      ``m_k1_k5_se``, the mean of ``k = 1`` less ``k = 5`` paired within
      each replicate and its standard error, over ``m_k1_k5_units``
      replicates holding both; and ``paper_vine``.
  """
  vine = paper_suffix(paper_vine)[1:]
  entry = ["dgp", "d", "n", "backend", "arm"]
  first, last = GAIN_SIZES[0], GAIN_SIZES[-1]
  empty = pd.DataFrame(columns=[*entry, "units", "paper_vine"])
  if scores.empty:
    return empty
  picked = (scores["arm"] == "chain") | (scores["vine_kind"] == vine)
  rows = scores[picked & scores["k"].isin(GAIN_SIZES)]
  if rows.empty:
    return empty
  levels = describe(rows, (*entry, "k", "metric"))
  wide = levels.pivot_table(
    index=entry, columns=["metric", "k"], values="mean", aggfunc="first"
  )
  wide.columns = [f"{metric}_k{k}" for metric, k in wide.columns]
  units = rows.groupby(entry)["rep"].nunique().rename("units")
  table = pd.concat([units, wide], axis=1)
  unit = [*entry, *_present(rows, ("setting", "rep", "n_test")), "metric"]
  per_k = rows.pivot_table(
    index=unit, columns="k", values="value", aggfunc="first"
  )
  if {first, last} <= set(per_k.columns):
    diff = (per_k[first] - per_k[last]).dropna().rename("diff").reset_index()
    gain = describe(diff, (*entry, "metric"), "diff")
    for metric, part in gain.groupby("metric"):
      name = f"{metric}_k{first}_k{last}"
      named = part.set_index(entry)[["mean", "se", "units"]].rename(
        columns={"mean": name, "se": f"{name}_se", "units": f"{name}_units"}
      )
      table = table.join(named)
  table = table.reset_index().assign(paper_vine=vine)
  return table.sort_values(entry).reset_index(drop=True)


def _s1_comparisons(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
  reps: Mapping[int | None, Collection[int]] | None = None,
) -> dict[str, pd.DataFrame]:
  """S1's paired comparisons of ``scores``: see :func:`s1_tables`."""
  asked = partial(_asked_reps, reps)
  out: dict[str, pd.DataFrame] = {}
  by_s1b = ("dgp", "d", "n", "backend", "copula_backend", "metric")
  out.update(
    _stored_vine_tables("table_s1b_stored_vine", scores, masses, by_s1b)
  )
  if _paper(scores["decomposition"], paper_vine).any():
    out["table_s1b_paper_vine"] = _s1b_paper_vine(
      scores, failed, paper_vine, asked
    )
    out["table_s1b_paper_vine_averaged"] = _onedir_vine(
      scores, masses, failed, paper_vine
    )
    out.update(onedir_cv_tables(scores, masses, failed, paper_vine))
  by_s1c = ("d", "backend", "arm", "metric")
  reference = _reference("s1", paper_vine)
  versus = against(scores, reference, _pairing("pit_folds"))
  chains = scores[(scores["arm"] == "chain").to_numpy(dtype=bool)]
  chain = against(chains, S1_CHAIN_REFERENCE, _pairing("pit_folds"))
  out["table_s1c"] = pd.concat(
    [
      _per_dgp_and_all(versus, by_s1c, "diff").assign(
        reference=reference["vine_kind"]
      ),
      _per_dgp_and_all(chain, by_s1c, "diff").assign(reference="chain"),
    ],
    ignore_index=True,
  )
  by_n = ("d", "n", "backend", "arm", "metric")
  out["table_s1c_n"] = pd.concat(
    [
      _per_dgp_and_all(versus, by_n, "diff").assign(
        reference=reference["vine_kind"]
      ),
      _per_dgp_and_all(chain, by_n, "diff").assign(reference="chain"),
    ],
    ignore_index=True,
  )
  out["table_s1c_gain"] = _per_dgp_and_all(
    _gain(scores), ("d", "backend", "arm", "metric"), "gain"
  )
  out.update(_s1_judged(scores, masses.get("corrected_cv"), paper_vine, reps))
  return out


def _s1_judged(
  scores: pd.DataFrame,
  corrected_cv: pd.DataFrame | None,
  paper_vine: str,
  reps: Mapping[int | None, Collection[int]] | None,
) -> dict[str, pd.DataFrame]:
  """S1's comparisons that ``clear`` judges, all of them and no other.

  ``table_s1d`` (:func:`constant_table`), then ``chain_vine_densities`` and
  ``chain_vine`` (:func:`_chain_vine`). :func:`cpu_rule_table` reads its
  comparisons from here, so a table given ``clear`` belongs here too, except
  :func:`s1_vine_differences`, which pools over the entries that the rule
  reads one by one.
  """
  out: dict[str, pd.DataFrame] = {}
  if _references_held(scores):
    out["table_s1d"] = constant_table(
      scores,
      corrected_cv,
      _constant_versus(paper_vine),
      _reference_versus(paper_vine),
    )
  asked = partial(_asked_reps, reps)
  return {**out, **_chain_vine(scores, paper_vine, asked=asked)}


@dataclass(frozen=True)
class CpuRule:
  """The cells whose vine is read moved, and by how much.

  Another number of CPUs can move a TabPFN fit slightly, so a vine fitted
  with another number than its entry's others may be off by a small amount.
  Each verdict that rests on such a vine is read again with the vine moved
  by ``limit``, up and down.

  Attributes
  ----------
  cells : tuple of str
      The keys of the cells whose vine was fitted with another CPU count.
  limit : float
      How far each one's vine is moved, in its joint and in its copula
      divergence.
  """

  cells: tuple[str, ...]
  limit: float

  def __post_init__(self) -> None:
    """Refuse an empty or repeated list and a limit that moves nothing."""
    if not self.cells or len(set(self.cells)) != len(self.cells):
      raise ValueError(
        "CpuRule.cells must name at least one cell, each once; got "
        f"{list(self.cells)}"
      )
    if not (math.isfinite(self.limit) and self.limit > 0.0):
      raise ValueError(
        f"CpuRule.limit must be positive and finite; got {self.limit}"
      )


#: The entries of S1's tables that ``clear`` judges.
_ENTRY: tuple[str, ...] = ("dgp", "d", "n", "backend")
#: One comparison of :func:`cpu_rule_table` in one entry.
_CPU_RULE_BY: tuple[str, ...] = (
  "table",
  "comparison",
  *_ENTRY,
  "metric",
  "vine",
)
#: What :func:`cpu_rule_table` says of each comparison, per combination of
#: signs.
_CPU_RULE_COLUMNS: tuple[str, ...] = (
  *_CPU_RULE_BY,
  "affected",
  "cells",
  "limit",
  "signs",
  "units",
  "mean",
  "se",
  "clear",
  "moved_mean",
  "moved_se",
  "moved_clear",
  "clear_changes",
)


def _moved(scores: pd.DataFrame, shifts: Mapping[str, float]) -> pd.DataFrame:
  """``scores`` with the vines of each cell in ``shifts`` moved by its value.

  Every vine of the cell's fit moves by the same amount
  (:data:`VINE_KINDS`: the averaged one and both densities), in both
  metrics, so a difference between two of them stays as it is.
  """
  vine = scores["vine_kind"].isin(VINE_KINDS).to_numpy(dtype=bool)
  shift = scores["cell"].map(dict(shifts)).fillna(0.0).to_numpy(dtype=float)
  return scores.assign(value=scores["value"] + np.where(vine, shift, 0.0))


def _judged_rows(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
  """The rows of :func:`_s1_judged` under one set of columns.

  ``chain_vine`` is left out, its rows being those of
  ``chain_vine_densities`` for the paper's vine.
  """
  columns = [*_CPU_RULE_BY, "units", "mean", "se", "clear"]
  frames: list[pd.DataFrame] = []
  densities = tables.get("chain_vine_densities", pd.DataFrame())
  if not densities.empty:
    kind = densities["vine"].astype(str).str.rsplit("-", n=1).str[-1]
    frames.append(
      densities.assign(
        table="chain_vine_densities", comparison="chain less " + kind
      )
    )
  constants = tables.get("table_s1d", pd.DataFrame())
  if not constants.empty:
    named = constants["arm"].astype(str) + " less "
    frames.append(
      constants.assign(
        table="table_s1d",
        comparison=named + constants["versus"].astype(str),
        vine=constants["versus_arm"],
      )
    )
  if not frames:
    return pd.DataFrame(columns=columns)
  rows = [cast("pd.DataFrame", frame[columns]) for frame in frames]
  return pd.concat(rows, ignore_index=True)


def _moved_readings(
  scores: pd.DataFrame,
  corrected_cv: pd.DataFrame | None,
  cells: Sequence[str],
  limit: float,
  paper_vine: str,
  reps: Mapping[int | None, Collection[int]] | None,
) -> pd.DataFrame:
  """One entry's rows of :func:`cpu_rule_table`, without the verdict.

  ``scores`` and ``corrected_cv`` hold the entry alone, ``cells`` its listed
  cells. A cell counts in a comparison where moving it alone moves the
  mean: a corrected entry leaves out a cell whose mass is not estimable,
  and a withheld one has no mean.
  """

  def read(signs: Sequence[int]) -> pd.DataFrame:
    shifts = {
      cell: sign * limit for cell, sign in zip(cells, signs, strict=True)
    }
    corrected = None if corrected_cv is None else _moved(corrected_cv, shifts)
    tables = _s1_judged(_moved(scores, shifts), corrected, paper_vine, reps)
    return _judged_rows(tables).set_index(list(_CPU_RULE_BY))

  stored = read([0] * len(cells))
  counted: dict[str, pd.Series] = {}
  for cell in cells:
    alone = read([int(cell == other) for other in cells])
    step = (alone["mean"] - stored["mean"]).abs()
    counted[cell] = step > 0.5 * limit / stored["units"].astype(float)
  frames: list[pd.DataFrame] = []
  for signs in product((1, -1), repeat=len(cells)):
    moved = read(signs)
    table = stored.assign(
      affected=0,
      cells="",
      signs="",
      limit=limit,
      moved_mean=moved["mean"],
      moved_se=moved["se"],
      moved_clear=moved["clear"],
    )
    for cell, sign in zip(cells, signs, strict=True):
      table.loc[counted[cell], "affected"] += 1
      table.loc[counted[cell], "cells"] += f";{cell}"
      table.loc[counted[cell], "signs"] += "+" if sign > 0 else "-"
    table["cells"] = table["cells"].str.removeprefix(";")
    frames.append(table[table["affected"] > 0].reset_index())
  return pd.concat(frames, ignore_index=True)


def cpu_rule_table(
  scores: pd.DataFrame,
  corrected_cv: pd.DataFrame | None,
  rule: CpuRule,
  paper_vine: str = PAPER_VINE,
  reps: Mapping[int | None, Collection[int]] | None = None,
) -> pd.DataFrame:
  """Whether ``clear`` holds when the vines of ``rule``'s cells are moved.

  Each comparison that ``clear`` judges (``chain_vine_densities`` and
  ``table_s1d``) is built again by the functions that write it, with the
  vines of the listed cells moved by ``rule.limit``, up or down in each
  cell, at every combination of signs. A comparison of the vine densities
  with each other, or with the averaged vine, would not move: one fit gives
  all three.

  Parameters
  ----------
  scores : pandas.DataFrame
      :func:`full_scores` of the cells, with ``vine_kind``.
  corrected_cv : pandas.DataFrame or None
      :func:`mass_tables`' ``corrected_cv`` of the same cells, for the
      averaged vine renormalized by its mass; the mass itself is not moved.
  rule : CpuRule
      The cells and the limit.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.
  reps : mapping of int or None to collection of int, or None, default=None
      The replicates asked for, as in :func:`s1_tables`.

  Returns
  -------
  pandas.DataFrame
      One row per comparison (``table``, the file that holds it, and
      ``comparison``, such as ``chain less orders`` or ``constant-vine
      less averaged_cv``), entry (``dgp``, ``d``, ``n``, ``backend``),
      ``metric`` and combination of signs, for the comparisons with a mean
      in the tables that read a vine of a listed cell: ``vine``, its
      label; ``affected``, how many listed cells it reads, and ``cells``,
      their keys; ``limit``; ``signs``, which way each cell's vine
      divergence is moved, in the order of ``cells``; ``units``,
      ``mean``, ``se`` and ``clear`` as the tables have them;
      ``moved_mean``, ``moved_se`` and ``moved_clear``; and
      ``clear_changes``, whether ``clear`` differs in any of the entry's
      combinations.

  Raises
  ------
  ValueError
      If a listed cell is not among ``scores``.
  """
  if absent := sorted(set(rule.cells) - set(scores["cell"])):
    raise ValueError(
      f"CpuRule.cells must be cells the tables read; got {absent}, which "
      "are not"
    )
  entry = list(_ENTRY)
  frames: list[pd.DataFrame] = []
  for _, group in scores[scores["cell"].isin(rule.cells)].groupby(entry):
    where = group[entry].drop_duplicates()
    corrected = None
    if corrected_cv is not None and not corrected_cv.empty:
      corrected = corrected_cv.merge(where, on=entry)
    frames.append(
      _moved_readings(
        scores.merge(where, on=entry),
        corrected,
        group.sort_values("rep")["cell"].astype(str).unique().tolist(),
        rule.limit,
        paper_vine,
        reps,
      )
    )
  out = pd.concat(frames, ignore_index=True)
  by = [*_CPU_RULE_BY, "signs"]
  # Two combinations read alike where one of the cells is not counted.
  out = out.drop_duplicates(by).sort_values(by, ignore_index=True)
  differs = out["clear"].astype(bool) != out["moved_clear"].astype(bool)
  changes = differs.groupby([out[key] for key in _CPU_RULE_BY]).transform("any")
  out = out.assign(clear_changes=changes)
  return cast("pd.DataFrame", out[list(_CPU_RULE_COLUMNS)])


def _refitted(collected: Collected, scores: pd.DataFrame) -> set[str]:
  """The cells whose vine densities come from a refit of their vine.

  They hold its averaged vine (:data:`REFIT_SUFFIX`), among ``scores`` where
  it is asked for, or in the added copy read beside them
  (:attr:`Collected.added`).
  """
  label = scores["decomposition"].astype(str)
  cells = {str(c) for c in scores.loc[label.str.endswith(REFIT_SUFFIX), "cell"]}
  added = collected.added
  if added.empty:
    return cells
  refit = added["arms"].astype(str).str.contains(rf"{REFIT_SUFFIX}(?:,|$)")
  read = added["status"] == "read"
  return cells | {str(c) for c in added.loc[read & refit, "cell"]}


def _s1_cpu_rule(
  collected: Collected,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  rule: CpuRule,
  paper_vine: str,
  reps: Mapping[int | None, Collection[int]] | None,
) -> pd.DataFrame:
  """``table_s1_cpu_rule``: :func:`cpu_rule_table` on both sets of points.

  ``points`` is ``all``, or ``unclipped`` for the comparisons
  ``table_s1_unclipped`` repeats. A listed cell whose vine was refitted is
  refused: its densities are the refit's, not of the fit in question.
  """
  if again := sorted(set(rule.cells) & _refitted(collected, scores)):
    raise ValueError(
      "CpuRule.cells must leave out a cell whose vine was refitted, whose "
      f"densities are the refit's; got {again}"
    )
  every = cpu_rule_table(
    scores, masses.get("corrected_cv"), rule, paper_vine, reps
  )
  every.insert(1, "points", "all")
  entries = scores.loc[scores["cell"].isin(rule.cells), list(_ENTRY)]
  near = scores.merge(entries.drop_duplicates(), on=list(_ENTRY))
  trimmed, corrected = _trimmed(
    _restrict(collected, set(near["cell"])), near, masses
  )
  # A cell stored without its transforms has no row in that check.
  kept = tuple(c for c in rule.cells if c in set(trimmed["cell"]))
  if not kept:
    return every
  fewer = cpu_rule_table(
    trimmed,
    corrected.get("corrected_cv"),
    replace(rule, cells=kept),
    paper_vine,
    reps,
  )
  fewer.insert(1, "points", "unclipped")
  return pd.concat([every, fewer], ignore_index=True)


def s1_scores_by_points(collected: Collected) -> dict[int, pd.DataFrame]:
  """S1's scores at each number of test points its cells are scored on.

  Parameters
  ----------
  collected : Collected
      S1's cells, holding scores.

  Returns
  -------
  dict of int to pandas.DataFrame
      :func:`full_scores` with ``vine_kind``, by number of points; the
      largest is the full design.

  Raises
  ------
  ValueError
      If the cells do not share one full design: an entry at fewer points
      is set against the same cells on all of theirs.
  """
  scores = collected.tables["scores"]
  size = scores.groupby("cell")["n_test"].max()
  if size.nunique() > 1:
    raise ValueError(
      "s1's cells must share one test design; got cells of "
      f"{size.value_counts().sort_index().to_dict()} test points"
    )
  return {
    int(points): _s1_scores(collected, int(points))[0]
    for points in sorted(scores["n_test"].unique())
  }


#: One entry of ``table_s1_test_points_entries``, at each number of points.
_POINTS_BY: tuple[str, ...] = (
  *_ENTRY,
  "metric",
  "arm",
  "versus",
  "versus_arm",
)
#: What :func:`fewer_points_tables` says of an entry, at the fewer points
#: and, under ``full_``, on the full design.
_POINTS_STATS: tuple[str, ...] = ("units", "mean", "se", "verdict")
#: The verdict of an entry whose 95% t interval holds zero.
NOT_CLEAR = "not clear"


def _points_rows(
  tables: Mapping[str, pd.DataFrame], paper_vine: str
) -> pd.DataFrame:
  """The entries of :func:`fewer_points_tables`' comparisons in ``tables``.

  From the tables of :func:`_s1_judged`: the chain less the paper's vine,
  and each constant copula less the chain and less the paper's vine, with
  ``verdict``, ``positive`` or ``negative`` as the mean where ``clear``
  holds, :data:`NOT_CLEAR` where it does not, and blank without a mean.
  """
  rows = _judged_rows(tables)
  if rows.empty:
    return pd.DataFrame(columns=[*_POINTS_BY, *_POINTS_STATS])
  sides = rows["comparison"].astype(str).str.split(" less ", n=1)
  rows = rows.assign(
    arm=sides.str[0], versus=sides.str[1], versus_arm=rows["vine"]
  )
  vine = paper_suffix(paper_vine)[1:]
  constant = rows["arm"].str.startswith(f"{CONSTANT}-")
  read = (constant & rows["versus"].isin(["chain", vine])) | (
    (rows["arm"] == "chain") & (rows["versus"] == vine)
  )
  rows = rows[read.to_numpy(dtype=bool)]
  clear = rows["clear"].to_numpy(dtype=bool)
  sign = np.where(rows["mean"] > 0.0, "positive", "negative")
  verdict = np.where(clear, sign, NOT_CLEAR)
  rows = rows.assign(
    units=rows["units"].astype(float),
    verdict=np.where(rows["mean"].isna(), "", verdict),
  )
  return cast(
    "pd.DataFrame",
    rows[[*_POINTS_BY, *_POINTS_STATS]].sort_values(
      list(_POINTS_BY), ignore_index=True
    ),
  )


def fewer_points_tables(
  scores: Mapping[int, pd.DataFrame],
  written: Mapping[str, pd.DataFrame],
  paper_vine: str = PAPER_VINE,
  reps: Mapping[int | None, Collection[int]] | None = None,
) -> dict[str, pd.DataFrame]:
  """S1's main verdicts on the first test points against the full design.

  A cell's test design is one Sobol sequence and its scores at fewer points
  are the means over the sequence's first ones
  (:func:`~npcc.experiments.dgps.sobol_test_points`), so the smaller designs
  are part of the larger one and of each other. The comparisons are the
  chain less the paper's vine and each constant copula less the chain and
  less the paper's vine, on densities alone: none reads a mass, which is
  stored for the full design only. Each entry at fewer points is worked out
  by the functions that write ``chain_vine`` and ``table_s1d``
  (:func:`_s1_judged`).

  Parameters
  ----------
  scores : mapping of int to pandas.DataFrame
      :func:`s1_scores_by_points` of the cells.
  written : mapping of str to pandas.DataFrame
      The summary's ``table_s1d`` and ``chain_vine_densities``, which the
      entries on the full design must equal.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.
  reps : mapping of int or None to collection of int, or None, default=None
      The replicates asked for, as in :func:`s1_tables`.

  Returns
  -------
  dict of str to pandas.DataFrame
      Empty where the cells hold one number of test points or none of the
      comparisons.
      ``table_s1_test_points_entries``: by entry (``dgp``, ``d``, ``n``,
      ``backend``), ``metric``, ``arm`` less ``versus`` (``versus_arm`` its
      label) and ``n_test``, the number of points: ``units``, ``mean``,
      ``se`` and ``verdict`` there, the same on the ``full_n_test`` points
      as ``full_*``; ``shift_se``, the mean less ``full_mean`` in units of
      ``full_se``; ``counted``, whether the entry holds the replicates
      asked for at both numbers of points; and ``changes``, whether a
      counted entry's two verdicts differ. ``verdict`` is ``positive`` or
      ``negative`` where the 95% t interval on ``units - 1`` degrees of
      freedom leaves zero out, else :data:`NOT_CLEAR`.
      ``table_s1_test_points``: by ``arm``, ``versus``, ``metric``,
      ``n_test`` and ``d``, ``all`` over every ``d``, with ``arm``
      ``constant`` for the constant copulas together: ``entries``, those
      counted, and ``left_out``, those not; ``full_clear``, how many are
      clear on the full design; ``changes``, how many verdicts change, in
      three parts: ``lost``, clear on the full design alone, ``gained``,
      clear on the fewer points alone, and ``flipped``, clear on both with
      opposite signs; ``largest_shift_se``, the largest ``shift_se`` in
      absolute value, and the entry it is of, ``largest_arm`` to
      ``largest_backend``.

  Raises
  ------
  ValueError
      If an entry on the full design differs from ``written``'s.
  """

  def entries(points: int) -> pd.DataFrame:
    judged = _s1_judged(scores[points], None, paper_vine, reps)
    return _points_rows(judged, paper_vine)

  *fewer, full = sorted(scores)
  whole = entries(full)
  if not whole.equals(_points_rows(written, paper_vine)):
    raise ValueError(
      f"table_s1_test_points must read on {full} test points what "
      "chain_vine and table_s1d hold; got other entries"
    )
  if not fewer or whole.empty:
    return {}
  by = list(_POINTS_BY)
  named = whole.rename(columns={c: f"full_{c}" for c in _POINTS_STATS})
  frames: list[pd.DataFrame] = []
  for points in fewer:
    found = entries(points).astype(whole.dtypes.to_dict())
    rows = named.merge(found, on=by, how="left")
    frames.append(rows.assign(n_test=points, full_n_test=full))
  table = pd.concat(frames, ignore_index=True)
  table["units"] = table["units"].fillna(0.0)
  table["verdict"] = table["verdict"].fillna("")
  asked = [len(_asked_reps(reps, int(d))) for d in table["d"]]
  counted = (
    (table["full_units"] == asked)
    & (table["units"] == table["full_units"])
    & table["full_mean"].notna()
  )
  table = table.assign(
    shift_se=(table["mean"] - table["full_mean"]) / table["full_se"],
    counted=counted,
    changes=counted & (table["verdict"] != table["full_verdict"]),
  )
  for column in ("units", "full_units"):
    table[column] = table[column].astype(int)
  full_columns = [f"full_{c}" for c in ("n_test", *_POINTS_STATS)]
  columns = [*by, "n_test", *_POINTS_STATS, *full_columns]
  table = cast(
    "pd.DataFrame", table[[*columns, "shift_se", "counted", "changes"]]
  )
  return {
    "table_s1_test_points": _points_counts(table),
    "table_s1_test_points_entries": table,
  }


def _points_counts(entries: pd.DataFrame) -> pd.DataFrame:
  """``table_s1_test_points`` from its entries: :func:`fewer_points_tables`."""
  named = entries.assign(of=entries["arm"])
  together = named[named["arm"].str.startswith(f"{CONSTANT}-")]
  every = pd.concat([named, together.assign(arm=CONSTANT)], ignore_index=True)
  by = ["arm", "versus", "metric", "n_test"]
  rows: list[dict[str, object]] = []
  for key, group in every.groupby(by, sort=True):
    dims: list[tuple[object, pd.DataFrame]] = [("all", group)]
    dims += [(d, part) for d, part in group.groupby("d", sort=True)]
    for d, part in dims:
      held = part[part["counted"]]
      before = held["full_verdict"] != NOT_CLEAR
      after = held["verdict"] != NOT_CLEAR
      row: dict[str, object] = {
        **dict(zip(by, cast("tuple[object, ...]", key), strict=True)),
        "d": d,
        "entries": len(held),
        "left_out": len(part) - len(held),
        "full_clear": int(before.sum()),
        "changes": int(held["changes"].sum()),
        "lost": int((before & ~after).sum()),
        "gained": int((~before & after).sum()),
        "flipped": int((before & after & held["changes"]).sum()),
      }
      shift = held["shift_se"].abs().dropna()
      if not shift.empty:
        largest = held.loc[shift.idxmax()]
        row["largest_shift_se"] = shift.max()
        row["largest_arm"] = largest["of"]
        row |= {f"largest_{c}": largest[c] for c in _ENTRY}
      rows.append(row)
  table = pd.DataFrame(rows)
  # An entry-less row has no largest shift, which would turn these to floats.
  sizes = _present(table, ("largest_d", "largest_n"))
  return table.astype(dict.fromkeys(sizes, "Int64"))


def _with_unclipped_controls(
  unclipped: pd.DataFrame, s2_unclipped: pd.DataFrame
) -> pd.DataFrame:
  """S1's check without the clipped points, with the controls' rows.

  Each control is computed again from both studies' rows of the check:
  :func:`s2_control` from ``table_s1d`` and ``table_s2_constant``, its rows
  under ``table = "table_s1d_s2"``, and :func:`s2_vine_control` from
  ``chain_vine`` and ``chain_vine_densities``, under ``"table_s1b_s2"``.
  """
  if unclipped.empty or s2_unclipped.empty or "table" not in s2_unclipped:
    return unclipped

  def rows(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    return cast("pd.DataFrame", frame[frame["table"] == table])

  controls = {
    "table_s1d_s2": s2_control(
      rows(unclipped, "table_s1d"), rows(s2_unclipped, "table_s2_constant")
    )
  }
  mine = rows(unclipped, "chain_vine")
  theirs = rows(s2_unclipped, "chain_vine_densities")
  if not mine.empty and not theirs.empty:
    controls["table_s1b_s2"] = s2_vine_control(mine, theirs)
  elif not mine.empty:
    logger.warning(
      "S1: S2's table_s2_unclipped has no chain_vine_densities rows; "
      "table_s1_unclipped repeats table_s1b_s2 nowhere"
    )
  added = [
    control.assign(table=name)
    for name, control in controls.items()
    if not control.empty
  ]
  return pd.concat([unclipped, *added], ignore_index=True)


#: The conditional arms a constant copula is read against, by role
#: (column ``versus``): the chain, the one-direction vine, and the averaged
#: vine renormalized by its control-variate mass (``averaged_cv``), the one
#: vine basis S1 and S2 share while S2 holds no one-direction vine. Where
#: the order mixture is the paper's vine, its role ``orders`` takes the
#: place of ``onedir`` (:func:`_constant_versus`).
CONSTANT_VERSUS: tuple[str, ...] = ("chain", "onedir", "averaged_cv")


#: The unconditional references a constant comparison also reads against
#: the chain and the paper's vine (``constant_table``'s ``references``):
#: the independence copula and, where the cells hold it, the recalibrated
#: independence copula.
REFERENCE_ARMS: tuple[str, ...] = (INDEPENDENCE, "recal")


def _reference_versus(paper_vine: str) -> tuple[str, ...]:
  """The roles :data:`REFERENCE_ARMS` are read against: chain, paper vine."""
  return ("chain", paper_suffix(paper_vine)[1:])


def _references_held(scores: pd.DataFrame) -> bool:
  """Whether the cells hold a constant copula or a reference to compare."""
  held = _constant(scores["decomposition"]) | scores["arm"].isin(REFERENCE_ARMS)
  return bool(held.any())


def _constant_versus(paper_vine: str) -> tuple[str, ...]:
  """:data:`CONSTANT_VERSUS`, its one-direction role the paper's vine."""
  vine = paper_suffix(paper_vine)[1:]
  return tuple(vine if role == "onedir" else role for role in CONSTANT_VERSUS)


#: The entries of the constant copulas' comparisons.
_CONSTANT_BY: tuple[str, ...] = (
  "dgp",
  "d",
  "n",
  "backend",
  "metric",
  "arm",
  "versus",
  "versus_arm",
)


def _versus_mask(scores: pd.DataFrame, role: str) -> pd.Series:
  """The rows of ``scores`` that play ``role`` (:data:`CONSTANT_VERSUS`)."""
  if role == "chain":
    column, wanted = "arm", "chain"
  else:
    column, wanted = "vine_kind", role.removesuffix("_cv")
  plays = (scores[column] == wanted).to_numpy(dtype=bool)
  return pd.Series(plays, index=scores.index)


def _constant_pairs(
  constant: pd.DataFrame, others: pd.DataFrame, role: str
) -> pd.DataFrame:
  """Each constant copula less the arm of its cell playing ``role``."""
  keys = _present(
    others, _pairing("backend", "pit_folds", "context_length", "native_levels")
  )
  other = others.loc[_versus_mask(others, role), [*keys, "arm", "value"]]
  other = other.rename(columns={"arm": "versus_arm", "value": "reference"})
  paired = constant.merge(other, on=keys, how="inner", validate="many_to_one")
  paired["diff"] = paired["value"] - paired["reference"]
  return paired.assign(versus=role)


def constant_table(
  scores: pd.DataFrame,
  corrected_cv: pd.DataFrame | None = None,
  versus: Sequence[str] = CONSTANT_VERSUS,
  references: Sequence[str] = (),
) -> pd.DataFrame:
  """Each constant copula less each conditional arm of its cell, paired.

  Parameters
  ----------
  scores : pandas.DataFrame
      :func:`full_scores` of the cells, with ``vine_kind``
      (:func:`_with_vine_kind`).
  corrected_cv : pandas.DataFrame or None, default=None
      :func:`mass_tables`' ``corrected_cv``, the averaged vine's
      divergence on its density renormalized by the control-variate mass,
      for the role ``averaged_cv``; ``None`` leaves that role out.
  versus : sequence of str, default=CONSTANT_VERSUS
      The roles read, among :data:`CONSTANT_VERSUS` and ``orders``, the
      order mixture's; a role no cell holds has no row.
  references : sequence of str, default=()
      Roles the unconditional references (:data:`REFERENCE_ARMS`) are
      read against too, such as ``("chain", "onedir")``: each reference
      the cells hold, less the arm playing each role, after every constant
      copula's rows and alike, under ``arm`` ``independence`` or
      ``recal``, at every ``d`` whether or not it holds a constant copula.

  Returns
  -------
  pandas.DataFrame
      By DGP, ``d``, ``n``, margin backend, metric, constant copula
      (``arm``, such as ``constant-vine``), ``versus`` and the arm playing
      it (``versus_arm``, such as ``vine-folds10-onedir``): ``units``,
      ``mean`` and ``se`` of the constant copula's divergence less the
      other arm's, paired within a replicate on the same margins, so that
      a positive value says the conditional arm is the closer to the
      truth; ``all_units``, the replicates holding both arms as scored,
      ``beyond_2se``, whether the mean is more than two of its standard
      errors from zero, and ``clear``, whether its 95% t interval on
      ``units - 1`` degrees of freedom leaves zero out. A constant copula
      is a density and is read as scored; an ``averaged_cv`` entry is on
      the replicates whose vine mass is estimable with its control, and
      withheld below :data:`MIN_REPORTED_SHARE` of ``all_units``.
  """
  columns = [*_present(scores, _CONSTANT_BY), "units", "mean", "se"]
  rules = ["all_units", "beyond_2se", "clear"]
  if scores.empty:
    return pd.DataFrame(columns=[*columns, *rules])
  constant = scores[_constant(scores["decomposition"]).to_numpy(dtype=bool)]
  tables = []
  for role in versus if not constant.empty else ():
    raw = describe(
      _constant_pairs(constant, scores, role), _CONSTANT_BY, "diff"
    )
    if not role.endswith("_cv"):
      tables.append(raw.assign(all_units=raw["units"]))
      continue
    if corrected_cv is None or corrected_cv.empty:
      continue
    if "vine_kind" not in corrected_cv.columns:
      continue
    table = describe(
      _constant_pairs(constant, corrected_cv, role), _CONSTANT_BY, "diff"
    )
    keys = _present(raw, [c for c in _CONSTANT_BY if c != "versus_arm"])
    reported = _reported(table, raw.drop(columns="versus_arm"), keys)
    # An entry with no corrected replicate takes the arm's name from raw.
    named = raw[[*keys, "versus_arm"]].rename(columns={"versus_arm": "named"})
    reported = reported.merge(named, on=keys, how="left")
    reported["versus_arm"] = reported["versus_arm"].fillna(reported["named"])
    tables.append(reported.drop(columns="named"))
  for arm in REFERENCE_ARMS:
    reference = scores[(scores["arm"] == arm).to_numpy(dtype=bool)]
    for role in references if not reference.empty else ():
      raw = describe(
        _constant_pairs(reference, scores, role), _CONSTANT_BY, "diff"
      )
      tables.append(raw.assign(all_units=raw["units"]))
  if not tables:
    return pd.DataFrame(columns=[*columns, *rules])
  table = pd.concat(tables, ignore_index=True)
  # A withheld entry's blanks come back from the merge as objects.
  for column in ("mean", "se", "units", "all_units"):
    table[column] = pd.to_numeric(table[column], errors="coerce")
  return _with_rules(table)


#: S2's role each role of S1's constant comparisons is set against in the
#: control: the same one. S2 holds no one-direction vine until its pass on
#: it is read, so until then the vine is compared on the averaged vine
#: renormalized by its control-variate mass alone.
S2_CONTROL_VERSUS: Mapping[str, str] = MappingProxyType(
  {role: role for role in (*CONSTANT_VERSUS, *PAPER_VINES)}
)


def s2_control(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
  """S1's constant-copula differences less S2's, at S2's ``d`` and ``n``.

  S2's truths are S1's processes at a fixed covariate value, so where the
  copula cannot depend on the covariates, S2's difference is what the
  constant copula loses for other reasons; S1's exceeding it by more than
  two standard errors is the plan's condition for putting S1's gain down
  to the covariates. The two studies are not paired, so their errors
  combine as independent.

  Parameters
  ----------
  s1 : pandas.DataFrame
      S1's :func:`constant_table`.
  s2 : pandas.DataFrame
      S2's :func:`constant_table`.

  Returns
  -------
  pandas.DataFrame
      By DGP, ``d``, ``n``, margin backend, metric, constant copula
      (``arm``) and S1's role (``s1_versus``) set against S2's
      (``s2_versus``, :data:`S2_CONTROL_VERSUS`): each study's
      ``versus_arm``, ``units``, ``mean`` and ``se`` (prefixed ``s1_``
      and ``s2_``), ``mean``, S1's less S2's, ``se``, the root of the sum
      of their squared errors, and ``beyond_2se``.
  """
  on = ["dgp", "d", "n", "backend", "metric", "arm"]
  stats = ["versus_arm", "units", "mean", "se"]
  columns = [
    *on,
    "s1_versus",
    "s2_versus",
    *(f"s1_{c}" for c in stats),
    *(f"s2_{c}" for c in stats),
    "mean",
    "se",
    "beyond_2se",
  ]
  if s1.empty or s2.empty:
    return pd.DataFrame(columns=columns)
  left = s1[[*on, "versus", *stats]].rename(
    columns={"versus": "s1_versus", **{c: f"s1_{c}" for c in stats}}
  )
  left["s2_versus"] = left["s1_versus"].map(S2_CONTROL_VERSUS)
  right = s2[[*on, "versus", *stats]].rename(
    columns={"versus": "s2_versus", **{c: f"s2_{c}" for c in stats}}
  )
  table = left.merge(right, on=[*on, "s2_versus"], how="inner")
  return cast(
    "pd.DataFrame", _s1_less_s2(table)[columns].reset_index(drop=True)
  )


def _s1_less_s2(table: pd.DataFrame) -> pd.DataFrame:
  """``mean``, S1's less S2's, with its ``se`` and ``beyond_2se``.

  The two studies are not paired, so the error is the root of the sum of
  their squared errors.
  """
  # S2's table is read back from its CSV, where a withheld entry is blank.
  sides = {
    column: pd.to_numeric(table[column], errors="coerce")
    for column in ("s1_mean", "s1_se", "s2_mean", "s2_se")
  }
  table = table.assign(**sides)
  table["mean"] = table["s1_mean"] - table["s2_mean"]
  table["se"] = np.sqrt(table["s1_se"] ** 2 + table["s2_se"] ** 2)
  table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  return table


def s2_vine_control(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
  """S1's chain less the paper's vine, less S2's, at S2's ``d`` and ``n``.

  :func:`s2_control` for the two conditional decompositions: S2's
  difference between them is there without any covariate, so S1's less
  S2's is what the covariates add to it. The two studies are not paired,
  so their errors combine as independent.

  Parameters
  ----------
  s1 : pandas.DataFrame
      S1's ``chain_vine``.
  s2 : pandas.DataFrame
      S2's :func:`chain_vine_densities`, whose rows name their vine.

  Returns
  -------
  pandas.DataFrame
      By DGP, ``d``, ``n``, backend, metric and ``vine``, the one both
      studies read: each study's ``units``, ``mean`` and ``se`` (prefixed
      ``s1_`` and ``s2_``), ``mean``, S1's less S2's, ``se``, the root of
      the sum of their squared errors, and ``beyond_2se``.

  Raises
  ------
  ValueError
      If S2 lacks the vine S1 reads at one of S2's ``d``.
  """
  on = list(_DENSITY_BY)
  stats = ["units", "mean", "se"]
  shared = set(s1.loc[s1["d"].isin(s2["d"]), "vine"])
  if lacking := sorted(shared - set(s2["vine"])):
    raise ValueError(
      f"s2 must hold the chain less the vine S1 reads, {lacking}; got "
      f"{sorted(set(s2['vine']))}"
    )
  sides = [
    frame[[*on, *stats]].rename(columns={c: f"{study}_{c}" for c in stats})
    for study, frame in (("s1", s1), ("s2", s2))
  ]
  table = _s1_less_s2(sides[0].merge(sides[1], on=on, how="inner"))
  return table.reset_index(drop=True)


def unclipped_scores(
  collected: Collected, scores: pd.DataFrame
) -> pd.DataFrame:
  """The joint divergences of ``scores`` without the clipped test points.

  Parameters
  ----------
  collected : Collected
      The cells, with their ``points`` and ``pointwise`` tables.
  scores : pandas.DataFrame
      :func:`full_scores` of the cells.

  Returns
  -------
  pandas.DataFrame
      The ``kl`` rows of ``scores`` whose cell has the transforms in its
      ``points`` table, ``value`` over the test points with no fitted
      transform outside ``[CLIP_EPS, 1 - CLIP_EPS]``
      (:func:`~npcc.experiments.summary.collect.unclipped_divergences`),
      the same points for every arm of a cell, with ``n_kept`` beside
      ``n_test`` and ``se`` blank.
  """
  kept = unclipped_divergences(collected)
  if kept.empty or scores.empty:
    return pd.DataFrame(columns=[*scores.columns, "n_kept"])
  on = ["cell", "decomposition", "copula_backend"]
  joint = scores[scores["metric"] == "kl"].drop(columns="value")
  out = joint.merge(
    kept[[*on, "n_kept", "value"]], on=on, how="inner", validate="one_to_one"
  )
  out["se"] = math.nan
  return cast("pd.DataFrame", out)


def clip_share(
  collected: Collected,
  study: str,
  eps: float = CLIP_EPS,
  by: Sequence[str] = ("d", "backend"),
) -> pd.DataFrame:
  """The share of test points outside ``[eps, 1 - eps]``, fitted and true.

  Parameters
  ----------
  collected : Collected
      The cells of one study, with their ``points`` tables.
  study : str
      The study's name, written in the ``study`` column.
  eps : float, default=CLIP_EPS
      As in :func:`~npcc.experiments.summary.collect.clipped_points`.
  by : sequence of str, default=("d", "backend")
      The cell axes of an entry, those of the tables whose points the share
      describes, so that each entry counts the cells of its own table
      entry and no other; those the cells lack are left out.

  Returns
  -------
  pandas.DataFrame
      Per entry of ``by``: ``cells``, ``points``,
      ``clipped_fitted`` and ``share_fitted``, at the margins'
      transforms (the ``points`` tables' ``u_<j>``); ``true_cells``,
      ``true_points``, ``clipped_true`` and ``share_true``, at the true
      transforms, over the cells whose ``arms`` rows count them
      (``clipped_true``, written by the constant copulas' pass at
      ``CLIP_EPS``), blank without one.
  """
  cells = collected.tables.get("cells", pd.DataFrame())
  axes = list(by) if cells.empty else _present(cells, by)
  keys = ["study", *axes]
  columns = [
    *keys,
    "cells",
    "points",
    "clipped_fitted",
    "share_fitted",
    "true_cells",
    "true_points",
    "clipped_true",
    "share_true",
  ]
  counts = clipped_points(collected, eps)
  if counts.empty or cells.empty:
    return pd.DataFrame(columns=columns)
  frame = counts.merge(
    cells[["cell", *axes]].drop_duplicates("cell"),
    on="cell",
    how="inner",
  )
  arms = collected.tables.get("arms", pd.DataFrame())
  true = pd.Series(math.nan, index=frame.index)
  if "clipped_true" in arms.columns:
    counted = arms.dropna(subset=["clipped_true"])
    per_cell = counted.groupby("cell")["clipped_true"].max()
    true = frame["cell"].map(per_cell).astype(float)
  frame = frame.assign(
    study=study,
    clipped_true=true,
    true_points=frame["n_test"].where(true.notna()),
  )
  table = cast(
    "pd.DataFrame",
    frame.groupby(keys, as_index=False, sort=True, dropna=False).agg(
      cells=("cell", "size"),
      points=("n_test", "sum"),
      clipped_fitted=("clipped_fitted", "sum"),
      true_cells=("clipped_true", "count"),
      true_points=("true_points", "sum"),
      clipped_true=("clipped_true", "sum"),
    ),
  )
  table["share_fitted"] = table["clipped_fitted"] / table["points"]
  known = table["true_cells"] > 0
  table["share_true"] = (table["clipped_true"] / table["true_points"]).where(
    known
  )
  table.loc[~known, ["true_points", "clipped_true"]] = math.nan
  return cast("pd.DataFrame", table[columns])


def _trimmed(
  collected: Collected,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, Mapping[str, pd.DataFrame]]:
  """:func:`unclipped_scores`, and them on the renormalized densities.

  The second is :func:`_corrections` by the ``mass_units`` of ``masses``,
  empty without them.
  """
  trimmed = unclipped_scores(collected, scores)
  units = masses.get("mass_units") if masses else None
  corrected: dict[str, pd.DataFrame] = {}
  if not trimmed.empty and units is not None and not units.empty:
    corrected = _corrections(trimmed, units)
  return trimmed, corrected


def _unclipped(
  study: str,
  collected: Collected,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
  reps: Mapping[int | None, Collection[int]] | None = None,
) -> dict[str, pd.DataFrame]:
  """The sensitivity check without the clipped points, and the clip share.

  ``table_<study>_unclipped`` holds every paired comparison of the joint
  divergence that the study's main tables hold, computed again on
  :func:`unclipped_scores`, its rows under ``table``, the main table they
  repeat; a mass-corrected comparison keeps each density's mass, which
  does not depend on the points scored. ``reps`` is :func:`s1_tables`',
  which S1 alone reads; S1's check also holds the pooled differences of
  ``table_s1_vines`` (:func:`s1_vine_differences`). ``<study>_clip_share``
  is :func:`clip_share`. Both are empty without the transforms.
  """
  trimmed, corrected = _trimmed(collected, scores, masses)
  out = {f"{study}_clip_share": clip_share(collected, study)}
  if trimmed.empty:
    out[f"table_{study}_unclipped"] = pd.DataFrame(columns=["table"])
    return out
  if study == "s1":
    tables = _s1_comparisons(trimmed, corrected, failed, paper_vine, reps)
    tables["table_s1_vines"] = s1_vine_differences(
      trimmed, corrected, paper_vine
    )
  else:
    tables = _s2_comparisons(trimmed, corrected, paper_vine)
  frames = [
    frame.assign(table=name)
    for name, frame in tables.items()
    if not frame.empty
  ]
  out[f"table_{study}_unclipped"] = (
    pd.concat(frames, ignore_index=True)
    if frames
    else pd.DataFrame(columns=["table"])
  )
  return out


#: What pairs two arms of one cell on one copula backend.
_ARM_PAIRING: tuple[str, ...] = (
  "backend",
  "pit_folds",
  "context_length",
  "native_levels",
  "copula_backend",
)
#: The entries of S1-b's tables of the paper's vine.
_ONEDIR_BY: tuple[str, ...] = (
  "dgp",
  "d",
  "n",
  "backend",
  "copula_backend",
  "arm",
  "metric",
)


def _s1b_paper_vine(
  scores: pd.DataFrame,
  failed: pd.DataFrame,
  paper_vine: str,
  asked: Callable[[int], Collection[int]],
) -> pd.DataFrame:
  """Chain less the paper's vine, shown only on the replicates asked for.

  The paper's vine is the one-direction vine unless ``paper_vine`` names
  the order mixture. Both are densities, so neither is corrected for mass.
  A cell in ``failed`` (:func:`_failed_refits`) is left out, its paper's
  vine being of the failed rebuild. An entry whose replicates are not
  exactly those ``asked`` gives for its ``d`` keeps its ``units`` and
  ``reps`` but withholds ``mean`` and ``se`` (:func:`_on_asked_reps`).
  """
  keys = _present(scores, _pairing(*_ARM_PAIRING))
  chain = scores[scores["decomposition"] == "chain"]
  paper = scores[_paper(scores["decomposition"], paper_vine)]
  paper = paper[~paper["cell"].isin(set(failed["cell"]))]
  paired = paper.merge(
    chain[[*keys, "value"]].rename(columns={"value": "chain"}),
    on=keys,
    how="inner",
  )
  paired["diff"] = paired["chain"] - paired["value"]
  table = describe(paired, _ONEDIR_BY, "diff")
  table = _on_asked_reps(table, paired, _ONEDIR_BY, asked)
  if paired.empty:
    return table
  return _count_failed(table, failed, paper_vine)


def _count_failed(
  table: pd.DataFrame,
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """``refit_failed``: each entry's cells left out for a failed rebuild."""
  table = table.assign(refit_failed=0)
  if failed.empty:
    return table
  lost = failed[_paper(failed["decomposition"], paper_vine)]
  if lost.empty:
    return table
  entries = [c for c in _present(lost, _ONEDIR_BY) if c in table.columns]
  counts = lost.groupby(entries, dropna=False)["cell"].nunique().rename("lost")
  table = table.merge(counts.reset_index(), on=entries, how="left")
  table["refit_failed"] = table["lost"].fillna(0).astype(int)
  return table.drop(columns="lost")


def _failed_refits(collected: Collected, scores: pd.DataFrame) -> pd.DataFrame:
  """The arms of a failed rebuild, by cell, with the cell's axes.

  :func:`~npcc.experiments.summary.collect.collect` has already left them
  out (:attr:`Collected.dropped`); the rows here count them. The cell's
  axes are its chain's, the one arm every cell holds.
  """
  columns = ["cell", "decomposition", "copula_backend"]
  dropped = collected.dropped
  if dropped.empty:
    return pd.DataFrame(columns=columns)
  failed = dropped.rename(columns={"arm": "decomposition"})[columns]
  axes = _present(scores, ("cell", "dgp", "d", "n", "backend", "metric"))
  chain = scores[scores["decomposition"] == "chain"][axes].drop_duplicates()
  failed = failed.merge(chain, on="cell", how="inner")
  failed["arm"] = _arm(failed)
  return cast("pd.DataFrame", failed.reset_index(drop=True))


def _onedir_vine_pairs(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """Each replicate's paper's vine less its averaged vine, as ``diff``.

  The paper's vine is the one-direction vine unless ``paper_vine`` names
  the order mixture; "one-direction" below reads as that vine.

  The averaged vine is the cell's refit-averaged vine where it holds one,
  so a rebuilt cell compares two vines of one rebuild, and the adopted vine
  otherwise. A refit in ``failed`` (:func:`_failed_refits`) is left out,
  its cell then having no pair, never read against the stored vine.
  Corrected (``version = "cv"``), the averaged vine's divergence is on its
  density renormalized by its control-variate mass (:func:`mass_tables`),
  on the replicates where that mass is estimable, the one-direction vine's
  as scored; ``version = "raw"`` reads both as scored.
  """
  cells = scores["cell"].drop_duplicates().to_numpy()
  averaged = pd.Series("vine", index=cells, dtype=object)
  refits = scores[
    scores["decomposition"].astype(str).str.endswith(REFIT_SUFFIX)
  ]
  averaged.update(refits.groupby("cell")["decomposition"].first())
  on = ["cell", "decomposition", "copula_backend"]
  frames = []
  for version, frame in (("raw", scores), ("cv", masses.get("corrected_cv"))):
    if frame is None or frame.empty:
      continue
    marked = frame.merge(failed.assign(failed=True), on=on, how="left")
    frame = frame[~marked["failed"].eq(True).to_numpy()]
    keys = _present(frame, _pairing(*_ARM_PAIRING))
    onedir = frame[_paper(frame["decomposition"], paper_vine)]
    vine = frame[
      frame["decomposition"].astype(str) == frame["cell"].map(averaged)
    ]
    reference = vine[[*keys, "value", "decomposition"]].rename(
      columns={"value": "reference", "decomposition": "averaged"}
    )
    paired = onedir.merge(reference, on=keys, how="inner")
    paired["diff"] = paired["value"] - paired["reference"]
    paired["rebuilt"] = (
      paired["averaged"].astype(str).str.endswith(REFIT_SUFFIX)
    )
    frames.append(paired.assign(version=version))
  if not frames:
    return pd.DataFrame()
  return cast("pd.DataFrame", pd.concat(frames, ignore_index=True))


def _onedir_vine(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """The paper's vine less the averaged vine, raw and CV-corrected.

  The pairs are :func:`_onedir_vine_pairs`'; a corrected entry is withheld
  as in every mass-corrected table.
  """
  by = (*_ONEDIR_BY, "version")
  paired = _onedir_vine_pairs(scores, masses, failed, paper_vine)
  if paired.empty:
    return pd.DataFrame(columns=[*by, "units", "mean", "se"])
  table = describe(paired, by, "diff")
  groups = _present(paired, by)
  rebuilt = paired.groupby(groups, as_index=False, dropna=False)[
    "rebuilt"
  ].sum()
  table = table.merge(rebuilt, on=groups, how="left")
  table = _count_failed(table, failed, paper_vine)
  return _withhold(table, _ONEDIR_BY)


#: The entries of the paper's vine against the corrected averaged vine,
#: pooled over DGPs and ``n`` in ``table_s1_paper_vine_averaged_cv_pooled``.
_ONEDIR_POOLED_BY: tuple[str, ...] = (
  "backend",
  "copula_backend",
  "d",
  "arm",
  "metric",
)


def onedir_cv_tables(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  failed: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """The paper's vine less the mass-corrected averaged vine.

  The paper's vine is the one-direction vine unless ``paper_vine`` names
  the order mixture; "one-direction" below reads as that vine.

  Each replicate's one-direction vine less its averaged vine renormalized
  by the control-variate mass (:func:`_onedir_vine_pairs`, ``version =
  "cv"``), paired within the replicate: positive where averaging the two
  directions helps. An entry (DGP, ``d``, ``n``, backend) passes the mass
  rule where at least :data:`MIN_REPORTED_SHARE` of its replicates have
  the pair; only the replicates that have it count. The corrected KL is an
  upper bound, which favors the one-direction vine.

  Parameters
  ----------
  scores : pandas.DataFrame
      :func:`full_scores` of S1's cells.
  masses : mapping of str to pandas.DataFrame
      :func:`mass_tables` of the same cells.
  failed : pandas.DataFrame
      :func:`_failed_refits`, whose cells are left out.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_s1_paper_vine_averaged_cv``: per entry and metric, ``units``, the
      replicates that have the pair, ``all_units``, those with the raw
      pair, ``passes``, the mass rule, and ``mean`` and ``se`` over the
      ``units``, withheld where the rule fails.
      ``table_s1_paper_vine_averaged_cv_pooled``: per backend, ``d`` and metric, one row per DGP with an entry that
      passes -- in each replicate the mean over the values of ``n`` that
      pass, then its ``mean`` and ``se`` over the replicates (``reps``),
      ``ns`` naming those values -- and one with ``dgp = "all"``, the mean
      over those DGPs with their errors combined as independent,
      ``reps`` the fewest of theirs, ``dgps`` naming them and
      ``dgps_left_out`` those with no entry that passes. ``metric = "kl"`` is the joint divergence and ``copula_kl``
      the copula's at the true PITs. Both empty without a corrected pair.
  """
  pairs = _onedir_vine_pairs(scores, masses, failed, paper_vine)
  if pairs.empty or not (pairs["version"] == "cv").any():
    return {}
  entry = _present(pairs, _ONEDIR_BY)
  raw = describe(pairs[pairs["version"] == "raw"], entry, "diff")
  cv = pairs[pairs["version"] == "cv"]
  table = _reported(describe(cv, entry, "diff"), raw, entry)
  table["passes"] = table["units"] >= MIN_REPORTED_SHARE * table["all_units"]
  table["passes"] = table["passes"] & (table["units"] > 0)
  passing = table.loc[table["passes"], entry]
  kept = cv.merge(passing, on=entry, how="inner")
  pooled_by = _present(pairs, _ONEDIR_POOLED_BY)
  per_rep = cast(
    "pd.DataFrame",
    kept.groupby([*pooled_by, "dgp", "rep"], as_index=False, dropna=False)[
      "diff"
    ].mean(),
  )
  per_dgp = describe(per_rep, (*pooled_by, "dgp"), "diff").rename(
    columns={"units": "reps"}
  )
  ns = (
    passing.groupby([*pooled_by, "dgp"], dropna=False)["n"]
    .agg(lambda n: ",".join(str(int(v)) for v in sorted(set(n))))
    .rename("ns")
    .reset_index()
  )
  per_dgp = per_dgp.merge(ns, on=[*pooled_by, "dgp"], how="left")
  every = table[[*pooled_by, "dgp"]].drop_duplicates()
  rows: list[dict[str, object]] = []
  for key, group in every.groupby(pooled_by, dropna=False):
    values = dict(zip(pooled_by, key, strict=True))
    mask = np.ones(len(per_dgp), dtype=bool)
    for column, value in values.items():
      mask &= (per_dgp[column] == value).to_numpy()
    held = per_dgp[mask]
    used = sorted(str(g) for g in held["dgp"])
    left_out = sorted(set(map(str, group["dgp"])) - set(used))
    k = len(held)
    rows.append(
      {
        **values,
        "dgp": "all",
        "reps": int(held["reps"].min()) if k else 0,
        "mean": float(held["mean"].mean()) if k else math.nan,
        "se": float(np.sqrt((held["se"] ** 2).sum()) / k) if k else math.nan,
        "dgps": ",".join(used),
        "dgps_left_out": ",".join(left_out),
      }
    )
  pooled = pd.concat([per_dgp, pd.DataFrame(rows)], ignore_index=True)
  return {
    "table_s1_paper_vine_averaged_cv": table,
    "table_s1_paper_vine_averaged_cv_pooled": pooled,
  }


def _copula_per_term(arms: pd.DataFrame) -> pd.DataFrame:
  """The copula divergence per vine edge and per chain factor."""
  out = arms[arms["metric"] == "copula_kl"].drop(columns=["lo", "hi"])
  d = out["d"].astype(float)
  edges = d * (d - 1.0) / 2.0
  factors = d - 1.0
  out = out.assign(
    per_edge=out["mean"] / edges,
    se_per_edge=out["se"] / edges,
    per_factor=out["mean"] / factors,
    se_per_factor=out["se"] / factors,
  )
  terms = np.select(
    [out["decomposition"] == "vine", out["decomposition"] == "chain"],
    [edges, factors],
    default=np.nan,
  )
  out["per_term"] = out["mean"] / terms
  return cast("pd.DataFrame", out.reset_index(drop=True))


#: The smallest dimension of the high-dimensional view of S1.
HIGH_D = 10


def _high_d(arms: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
  """Each arm beside independence for ``d >= HIGH_D``, with its gain."""
  cell = ["dgp", "d", "n", "backend", "metric"]
  big = arms[arms["d"] >= HIGH_D]
  indep = big[big["arm"] == INDEPENDENCE][[*cell, "mean"]].rename(
    columns={"mean": "independence"}
  )
  rows = big[big["arm"] != INDEPENDENCE][[*cell, "arm", "units", "mean", "se"]]
  gains = _gain(scores)
  gains = gains[gains["d"] >= HIGH_D]
  gain = describe(gains, (*cell, "arm"), "gain")
  gain = gain[[*cell, "arm", "units", "mean", "se"]].rename(
    columns={"units": "gain_units", "mean": "gain", "se": "gain_se"}
  )
  out = rows.merge(indep, on=cell, how="left").merge(
    gain, on=[*cell, "arm"], how="left"
  )
  out["gain_lo"] = out["gain"] - 2.0 * out["gain_se"]
  out["gain_hi"] = out["gain"] + 2.0 * out["gain_se"]
  return cast(
    "pd.DataFrame", out.sort_values([*cell, "arm"]).reset_index(drop=True)
  )


def paper_vine_missing(
  study: str, scores: pd.DataFrame, paper_vine: str = PAPER_VINE
) -> pd.DataFrame:
  """The cells that hold a vine density but not the paper's vine.

  Such a cell was reached by a pass that read the other density alone,
  such as a one-direction pass at an ``n`` the order mixture was not run
  at. Its rows enter no table of the paper's vine, so those tables read
  the cells that hold it, with their ``units``, and never the other
  density in its place.

  Parameters
  ----------
  study : str
      The study's name, for the warning.
  scores : pandas.DataFrame
      The scores read.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      One row per such cell and part: its axes and ``paper_vine``.
  """
  axes = _present(scores, ("part", "cell", "dgp", "d", "n", "backend", "rep"))
  if scores.empty:
    return pd.DataFrame(columns=[*axes, "paper_vine"])
  label = scores["decomposition"]
  unit = _present(scores, ("part", "cell"))
  dense = scores.loc[_density(label).to_numpy(dtype=bool), unit]
  paper = scores.loc[_paper(label, paper_vine).to_numpy(dtype=bool), unit]
  lacking = dense.drop_duplicates().merge(
    paper.drop_duplicates(), on=unit, how="left", indicator=True
  )
  lacking = lacking[lacking["_merge"] == "left_only"][unit]
  missing = scores[axes].drop_duplicates().merge(lacking, on=unit)
  if not missing.empty:
    logger.warning(
      "%s: %d cells hold a vine density but not the paper's vine (%s), "
      "listed in paper_vine_missing.csv; its tables read the other cells",
      study,
      len(missing),
      paper_suffix(paper_vine),
    )
  return cast(
    "pd.DataFrame",
    missing.sort_values(axes)
    .reset_index(drop=True)
    .assign(paper_vine=paper_vine),
  )


def _warn_unheld(study: str, scores: pd.DataFrame, paper_vine: str) -> None:
  """Warn where no row is the paper's vine, so its tables are left out."""
  if scores.empty or _paper(scores["decomposition"], paper_vine).any():
    return
  logger.warning(
    "%s: no cell holds the paper's vine (labels ending in %s; ask for them "
    "with --arm); the tables that read it are left out or blank",
    study,
    paper_suffix(paper_vine),
  )


#: The vines ``table_<study>_vines`` sets side by side, with the chain, by
#: ``vine_version``: the averaged vine as scored and renormalized by its
#: control-variate mass (``averaged_cv``), the one-direction vine, the
#: order mixture, and the chain on the same backend.
VINE_VERSIONS: tuple[str, ...] = (
  "averaged",
  "averaged_cv",
  *PAPER_VINES,
  "chain",
)
#: The note of a vine version no cell of an entry holds.
NOT_HELD = "no cell holds it"
#: The note of a difference from the paper's vine where no cell holds that.
NO_PAPER_VINE = "no cell holds the paper's vine"


def _versioned(frame: pd.DataFrame) -> pd.DataFrame:
  """The rows that are a vine version or the chain, with ``vine_version``."""
  version = frame["vine_kind"].where(frame["vine_kind"].notna(), None)
  version = version.where(frame["arm"] != "chain", "chain")
  kept = frame.assign(vine_version=version)
  return cast("pd.DataFrame", kept[kept["vine_version"].notna()])


def vine_versions(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  by: Sequence[str],
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """The averaged vine, both vine densities and the chain, side by side.

  Each version of :data:`VINE_VERSIONS` is read off the rows that play it
  (``vine_kind``, see :func:`_with_vine_kind`, and the chain on the cell's
  own backend), its divergence pooled within ``by`` over every other axis
  -- the DGPs and ``n`` -- as each replicate's mean over its cells, then
  over the replicates (:func:`pool`). Beside each level, the version less
  the paper's vine, paired within a replicate and cell before pooling.

  Parameters
  ----------
  scores : pandas.DataFrame
      :func:`full_scores` of the cells, with ``vine_kind``.
  masses : mapping of str to pandas.DataFrame
      :func:`mass_tables` of the same cells, for ``averaged_cv``; empty
      leaves that version unheld.
  by : sequence of str
      The entries, such as ``("backend", "d", "metric")``.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      Per entry and ``vine_version``: ``arms``, the labels read; ``units``,
      ``mean``, ``se`` and ``cells`` of the divergence; ``diff_units``,
      ``diff_mean``, ``diff_se`` and ``diff_cells`` of the version less
      the paper's vine; ``paper``, whether it is the paper's vine,
      ``paper_vine``, which that is, and ``note``. A version an entry's
      cells do not hold, such as the order mixture before its pass, has a
      row of its own with ``units`` 0 and ``note`` reading so; an
      ``averaged_cv`` level resting on fewer than
      :data:`MIN_REPORTED_SHARE` of the averaged vine's cells is withheld.
  """
  vine = paper_suffix(paper_vine)[1:]
  keys = [*_present(scores, by), "vine_version"]
  columns = [
    *keys,
    "arms",
    "units",
    "mean",
    "se",
    "cells",
    "diff_units",
    "diff_mean",
    "diff_se",
    "diff_cells",
    "paper",
    "paper_vine",
    "note",
  ]
  if scores.empty or "vine_kind" not in scores.columns:
    return pd.DataFrame(columns=columns)
  frames = [_versioned(scores)]
  corrected = masses.get("corrected_cv") if masses else None
  if corrected is not None and "vine_kind" in corrected.columns:
    averaged = corrected[corrected["vine_kind"] == "averaged"]
    frames.append(averaged.assign(vine_version="averaged_cv"))
  long = pd.concat(frames, ignore_index=True)
  if long.empty:
    return pd.DataFrame(columns=columns)
  table = pool(long, keys, "value")
  labels = (
    long.groupby(keys, dropna=False)["decomposition"]
    .agg(lambda g: ",".join(sorted({str(v) for v in g})))
    .rename("arms")
    .reset_index()
  )
  table = table.merge(labels, on=keys, how="left")
  pairing = _present(long, _pairing("part", "backend", *_ARM_PAIRING[1:-1]))
  reference = long.loc[long["vine_version"] == vine, [*pairing, "value"]]
  paired = long.merge(
    reference.rename(columns={"value": "reference"}), on=pairing, how="inner"
  )
  paired["diff"] = paired["value"] - paired["reference"]
  diffs = pool(paired, keys, "diff").rename(
    columns={
      "units": "diff_units",
      "mean": "diff_mean",
      "se": "diff_se",
      "cells": "diff_cells",
    }
  )
  table = table.merge(diffs, on=keys, how="left")
  entry = keys[:-1]
  raw = table.loc[table["vine_version"] == "averaged", [*entry, "cells"]]
  table = table.merge(
    raw.rename(columns={"cells": "averaged_cells"}), on=entry, how="left"
  )
  shy = (table["vine_version"] == "averaged_cv") & (
    table["cells"] < MIN_REPORTED_SHARE * table["averaged_cells"]
  )
  table.loc[shy, ["mean", "se", "diff_mean", "diff_se"]] = math.nan
  table["note"] = np.where(shy, "withheld: too few masses", "")
  table = table.drop(columns="averaged_cells")
  held = set(map(tuple, table[keys].astype(str).to_numpy().tolist()))
  blanks = [
    {**dict(zip(entry, values, strict=True)), "vine_version": version}
    for values in table[entry].drop_duplicates().itertuples(index=False)
    for version in VINE_VERSIONS
    if (*map(str, values), version) not in held
  ]
  if blanks:
    unheld = pd.DataFrame(blanks).assign(units=0, cells=0, note=NOT_HELD)
    table = pd.concat([table, unheld], ignore_index=True)
  order = {v: i for i, v in enumerate(VINE_VERSIONS)}
  table = table.assign(
    paper=table["vine_version"] == vine,
    paper_vine=vine,
    _order=table["vine_version"].map(order),
  ).sort_values([*entry, "_order"])
  return cast(
    "pd.DataFrame", table.drop(columns="_order")[columns].reset_index(drop=True)
  )


def s1_vine_differences(
  scores: pd.DataFrame,
  corrected: Mapping[str, pd.DataFrame],
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """``table_s1_vines``' differences from the paper's vine, each judged.

  Parameters
  ----------
  scores : pandas.DataFrame
      The divergences to compare, with ``vine_kind``, such as
      :func:`unclipped_scores`.
  corrected : mapping of str to pandas.DataFrame
      ``scores`` on the renormalized densities, its ``corrected_cv`` read
      for ``averaged_cv``; empty leaves that version unheld.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      :func:`vine_versions` by backend, ``d`` and metric without the paper's
      vine's own rows: ``units``, ``mean``, ``se`` and ``cells`` are those of
      the version less the paper's vine, with ``beyond_2se`` and ``clear``
      (:func:`_with_rules`). A row that lacks either side has 0 ``units``
      and a blank ``mean``, and its ``note`` says which.
  """
  table = vine_versions(
    scores, corrected, ("backend", "d", "metric"), paper_vine
  )
  if table.empty:
    return table
  sides = ["units", "mean", "se", "cells"]
  table = table[~table["paper"].astype(bool)]
  table = table.drop(columns=[*sides, "paper"]).rename(
    columns={f"diff_{side}": side for side in sides}
  )
  for side in ("units", "cells"):
    table[side] = table[side].astype(float).fillna(0.0)
  alone = (table["units"] == 0) & (table["note"] == "")
  table.loc[alone, "note"] = NO_PAPER_VINE
  return _with_rules(table.reset_index(drop=True))


def _per_dgp_and_all(
  frame: pd.DataFrame, by: Sequence[str], value: str
) -> pd.DataFrame:
  """Pool per DGP over ``n``, then over DGPs and ``n`` as ``dgp = "all"``."""
  per_dgp = pool(frame, ("dgp", *by), value)
  pooled = pool(frame, by, value).assign(dgp="all")
  return pd.concat([per_dgp, pooled], ignore_index=True)


def _mass_outputs(
  masses: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
  """The tables of the masses themselves; none without masses."""
  if not masses:
    return {}
  return {
    "mass": masses["mass"],
    "mass_units": masses["mass_units"],
    "mass_side": masses["mass_side"],
    "mass_reporting": mass_reporting(masses["mass"]),
  }


def s2_tables(
  collected: Collected, *, paper_vine: str = PAPER_VINE
) -> dict[str, pd.DataFrame]:
  """S2, the unconditional study: Table S2.

  Parameters
  ----------
  collected : Collected
      S2's cells.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`: ``chain_vine``'s, and
      the role that the one-direction vine plays in ``table_s2_constant``.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_s2``: each arm's divergence by DGP, ``n`` and margin backend,
      with ``diff_mean`` and ``diff_se``, the arm less the constant TLL vine
      (:data:`S2_REFERENCE`) fitted on the same backend's transforms,
      paired; without it in the cells, the differences are blank.
      ``mass`` and ``mass_units``: as in S1. ``chain_vine_densities``: the
      chain less each vine density the cells hold, ``vine`` naming it
      (:func:`chain_vine_densities`); ``chain_vine``: its rows of the
      paper's vine, left out where no cell holds that one.
      ``chain_stored_vine``, ``chain_stored_vine_mass_corrected`` and
      ``chain_stored_vine_mass_cv_corrected``: the chain less the averaged
      vine the runs stored, raw and with each mass correction, as in S1.
      ``table_s2_constant``: each constant copula less the chain, the
      CV-corrected averaged vine and, where the cells hold it, the
      one-direction vine, then the independence copula (and recal where
      held) less the chain and less the paper's vine
      (:func:`constant_table`), the control of S1's Table S1-d.
      ``table_s2_unclipped`` and ``s2_clip_share``: as in S1, the
      comparisons being ``table_s2``'s paired columns, the chain less
      vine tables and ``table_s2_constant``. ``table_s2_vines``: the
      averaged vine, both vine densities and the chain side by side
      (:func:`vine_versions`).
  """
  scores = full_scores(collected.tables.get("scores", pd.DataFrame()))
  if scores.empty:
    return {}
  scores = _with_vine_kind(scores, collected)
  _warn_unheld("S2", scores, paper_vine)
  by = ("dgp", "d", "n", "backend", "arm", "metric")
  means = describe(scores, by)
  masses = mass_tables(collected, scores)
  comparisons = _s2_comparisons(scores, masses, paper_vine)
  keys = _present(means, by)
  paired = comparisons.pop("table_s2")
  out = {"table_s2": means.merge(paired, on=keys, how="left")}
  missing = paper_vine_missing("S2", scores, paper_vine)
  if not missing.empty:
    out["paper_vine_missing"] = missing
  out.update(comparisons)
  out.update(_mass_outputs(masses))
  out.update(
    _unclipped("s2", collected, scores, masses, pd.DataFrame(), paper_vine)
  )
  out["table_s2_vines"] = vine_versions(
    scores, masses, ("backend", "d", "metric"), paper_vine
  )
  return out


def _s2_comparisons(
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """S2's paired comparisons of ``scores``: see :func:`s2_tables`.

  ``table_s2`` holds only the paired columns, each arm less
  :data:`S2_REFERENCE`; every other table is as in :func:`s2_tables`.
  """
  by = ("dgp", "d", "n", "backend", "arm", "metric")
  versus = against(scores, S2_REFERENCE, _pairing("backend", "pit_folds"))
  out = {
    "table_s2": describe(versus, by, "diff").rename(
      columns={"units": "pairs", "mean": "diff_mean", "se": "diff_se"}
    )
  }
  by_vine = ("dgp", "d", "n", "backend", "copula_backend", "metric")
  out.update(_stored_vine_tables("chain_stored_vine", scores, masses, by_vine))
  if _references_held(scores):
    out["table_s2_constant"] = constant_table(
      scores,
      masses.get("corrected_cv"),
      _constant_versus(paper_vine),
      _reference_versus(paper_vine),
    )
  out.update(_chain_vine(scores, paper_vine))
  return out


def _points_margins(collected: Collected, keys: pd.Series) -> pd.DataFrame:
  """Per-variable margin divergences and test-transform spreads, per cell.

  They come from the ``points`` columns ``margin_logpdf_<j>``,
  ``true_margin_logpdf_<j>`` and ``u_<j>``, which a cell computed before
  they were stored does not have; such a cell contributes no row.
  """
  rows: list[dict[str, object]] = []
  for key in keys:
    points = read_table(collected.cell_dir(str(key)) / "points", collected.fmt)
    j = 0
    while f"margin_logpdf_{j}" in points.columns:
      fitted = points[f"margin_logpdf_{j}"].to_numpy(dtype=float)
      true = points.get(f"true_margin_logpdf_{j}")
      u = points.get(f"u_{j}")
      rows.append(
        {
          "cell": key,
          "variable": j,
          "margin_kl": math.nan
          if true is None
          else float(np.mean(true.to_numpy(dtype=float) - fitted)),
          "test_pit_sd": math.nan
          if u is None
          else float(np.std(u.to_numpy(dtype=float), ddof=1)),
        }
      )
      j += 1
  return pd.DataFrame(rows)


def s3_tables(
  collected: Collected, *, paper_vine: str = PAPER_VINE
) -> dict[str, pd.DataFrame]:
  """S3, forecasting: Tables S3-a, S3-b and S3b, and the A1 backend choice.

  Every comparison with the one-direction vine below -- the reference of
  ``table_s3a``'s ``ref_*`` columns and the quantities of
  ``table_s3a_constant`` -- reads the vine ``paper_vine`` names instead,
  ``vine-orders`` for the order mixture; the other density stays an arm.

  Parameters
  ----------
  collected : Collected
      S3's cells, and S3b's for the quantile grid; the unit is the series.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``table_s3a``: each arm's divergence by ``d``, ``L`` and backend on
      every native level, with ``gain_mean`` and ``gain_se`` over
      independence and ``ref_mean`` and ``ref_se`` against the vine with
      TimesFM at ``L = 730``, and, where the cells hold pointwise tables,
      the divergence on the density renormalized by the control-variate
      mass (``cv_units``, ``cv_mean``, ``cv_se``; raw for an arm in
      :data:`NORMALIZED`, withheld as in the mass tables).
      ``table_s3a_chain_stored_vine``: chain less the averaged vine the
      runs stored.
      ``table_s3b_margins``: the margins' summed divergence per backend,
      ``d`` and ``L``; with ``variable``, per variable where the cells
      stored it, and the spread of the training and test transforms.
      ``table_s3b_grid``: each subset of the native levels' divergence
      less that of every native level, paired, by backend, decomposition,
      ``d`` and ``L``; the native levels themselves have no row. ``table_s3_split``: each arm's joint divergence split, by
      ``d``, ``L``, native levels and backend (S3 and S3b alike), into the
      margins' (``margin_kl``, summed, and ``margin_kl_<j>`` per variable
      where the cells stored it) and the copula's at the fitted transforms
      (``copula_kl_fitted``, joint less margins), beside the copula's at the
      true transforms (``copula_kl_true``); each with its ``_se``.
      ``margin_kl_vars`` is the per-variable sum, equal to ``margin_kl``.
      ``table_s3_split_units``: the same per series.
      ``table_s3a_recal``: at each ``d`` whose cells all hold the
      recalibrated independence copula, its divergence and the paired
      ``chain - recal``, ``vine - recal`` and ``recal - independence`` by
      ``L`` and backend, as ``quantity``, with ``vine``, the label of the
      stored vine ``vine - recal`` reads, blank in the other rows; a ``d``
      where only some cells hold it is left out, with a warning;
      ``table_s3a_recal_pooled``: the same with each series averaging its
      ``L``, over the series that have every one.
      ``table_s3a_constant``: by ``d``, ``L``, backend, metric and
      ``quantity``, the chain less the one-direction vine (read with
      ``--arm vine-onedir``) and each constant copula, on the fitted and
      on the recalibrated transforms, less the chain and less the
      one-direction vine, paired within a series, with ``beyond_2se``;
      ``table_s3a_constant_pooled``: the same with each series averaging
      its ``L``, over the series that have every one.
      ``table_s3a_backends``: TimesFM less each other backend (column
      ``backend``; ``reference`` names TimesFM), paired within a series,
      by ``d``, ``L``, metric and ``quantity``: each arm's divergence
      (``chain``, ``vine``, ``vine-onedir``, ``recal``, ``independence``
      and the constant copulas), each gain over recal and each
      comparison of ``table_s3a_constant``; ``kl`` reads at the fitted transforms, ``copula_kl`` at the
      true ones. ``table_s3a_backends_pooled``: the same with each series
      averaging its two ``L``.
      ``table_s3a_stored_vine_mass``: the averaged vine the runs stored
      against each other arm, raw and on its renormalized density (``version`` ``raw`` or ``cv``, and
      ``plain`` for ``chain - vine``, both arms corrected), by ``d``,
      ``L``, backend and metric: ``vine``, ``vine - recal`` (at the ``d``
      the recal tables keep), ``chain - vine`` and
      ``independence - vine``, the vine's gain over independence, paired
      within a series; a corrected entry is on the series whose masses are
      estimable (:func:`mass_tables`), ``all_units`` the raw entry's, and
      withheld below :data:`MIN_REPORTED_SHARE` of them.
      ``table_s3a_stored_vine_mass_pooled``: the same with each series averaging
      its ``L``, over the series that have every one.
      ``table_s3_length``: the longest ``L`` less the shortest
      (``long_length``, ``short_length``), paired within a series, by
      ``d``, backend and ``quantity``: the joint divergence of each arm,
      the vine's also in each corrected ``version``, and the margins'
      summed divergence (``margins``); ``negative`` counts the series whose
      difference is below zero.
      ``a1_backend``: see :func:`a1_backend_choice`. ``mass``,
      ``mass_units``: as in S1. ``chain_vine_densities``: the chain less
      each vine density the cells hold, by ``d``, ``L``, native levels,
      backend, metric and ``vine``, the density's label
      (:func:`chain_vine_densities`); ``chain_vine``: its rows of the
      paper's vine, left out where no cell holds that one.
      ``chain_stored_vine``, ``chain_stored_vine_mass_corrected`` and
      ``chain_stored_vine_mass_cv_corrected``: the chain less the averaged
      vine the runs stored, raw and with each mass correction.
      ``table_s3_vines``: the averaged vine, both vine densities and
      the chain side by side, by ``L`` (:func:`vine_versions`).
  """
  scores = full_scores(collected.tables.get("scores", pd.DataFrame()))
  if scores.empty:
    return {}
  scores = _with_vine_kind(scores, collected)
  by = ("d", "context_length", "native_levels", "backend", "arm", "metric")
  native = scores[scores["native_levels"] == "native"]
  vine = paper_suffix(paper_vine)[1:]
  if not native["vine_kind"].eq(vine).any():
    logger.warning(
      "S3: no cell holds the paper's vine (--arm vine-%s), the reference; "
      "table_s3a's ref_* columns are blank",
      vine,
    )
  means = describe(native, by)
  masses = mass_tables(collected, native)
  comparisons = _s3_comparisons(native, scores, masses, paper_vine)
  keys = _present(means, by)
  table = means.merge(comparisons.pop("table_s3a"), on=keys, how="left")
  out = {"table_s3a": _with_mass_columns(table, masses, by)}
  missing = paper_vine_missing("S3", scores, paper_vine)
  if not missing.empty:
    out["paper_vine_missing"] = missing
  out.update(_mass_outputs(masses))
  if "table_s3a_recal" in comparisons:
    comparisons["table_s3a_recal"] = _with_recal_vine(
      comparisons["table_s3a_recal"], collected, native, _S3_BY
    )
  out.update(comparisons)
  out["table_s3b_margins"] = _s3_margins(collected, native)
  split = _split_units(collected, scores)
  out["table_s3_split_units"] = split
  out["table_s3_split"] = _describe_split(split)
  out["a1_backend"] = a1_backend_choice(collected, native)
  out.update(_s3_unclipped(collected, scores, masses, paper_vine))
  out["table_s3_vines"] = vine_versions(
    native, masses, ("backend", "d", "context_length", "metric"), paper_vine
  )
  return out


#: The entries of S3's per-cell comparisons, besides the arm and metric.
_S3_BY: tuple[str, ...] = ("d", "context_length", "native_levels", "backend")


def _s3_comparisons(
  native: pd.DataFrame,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """S3's paired comparisons: see :func:`s3_tables`.

  ``native`` holds the scores on every native level, ``scores`` those of
  every set of levels (for the quantile grid), and ``masses`` is
  :func:`mass_tables`' output or, in the check without the clipped points,
  its corrections of the points kept. ``table_s3a`` holds only its paired
  columns, the gain over independence and the difference from the
  reference.
  """
  by = (*_S3_BY, "arm", "metric")
  gain = describe(_gain(native), by, "gain").rename(
    columns={"units": "gain_units", "mean": "gain_mean", "se": "gain_se"}
  )
  versus = against(native, _reference("s3", paper_vine), _pairing())
  ref = describe(versus, by, "diff").rename(
    columns={"units": "ref_units", "mean": "ref_mean", "se": "ref_se"}
  )
  keys = _present(gain, by)
  out = {"table_s3a": gain.merge(ref, on=keys, how="outer")}
  out["table_s3a_chain_stored_vine"] = describe(
    _chain_minus_vine(native), (*_S3_BY, "metric"), "diff"
  )
  by_vine = (*_S3_BY, "copula_backend", "metric")
  out.update(_stored_vine_tables("chain_stored_vine", native, masses, by_vine))
  grid = against(
    scores[scores["decomposition"] != INDEPENDENCE],
    {"native_levels": "native"},
    _pairing("backend", "context_length", "decomposition", "copula_backend"),
  )
  grid = grid[grid["native_levels"] != "native"]
  out["table_s3b_grid"] = describe(
    grid,
    ("d", "context_length", "backend", "native_levels", "arm", "metric"),
    "diff",
  )
  kept = _recal_dims(native)
  units = _s3_units(native, kept, paper_vine)
  out.update(_s3_recal(units))
  out.update(_s3_constant(units, paper_vine))
  out.update(_s3_backends(units))
  out.update(_s3_vine_mass(_s3_mass_units(native, masses, kept)))
  out["table_s3_length"] = _s3_length(native, masses)
  out.update(_chain_vine(native, paper_vine, (*_S3_BY, "metric", "vine")))
  return out


def _s3_unclipped(
  collected: Collected,
  scores: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """S3's check without the clipped points, and the clip share.

  As :func:`_unclipped`: ``table_s3_unclipped`` holds every comparison of
  :func:`_s3_comparisons` of the joint divergence again on
  :func:`unclipped_scores`, its rows under ``table``; ``s3_clip_share``
  is :func:`clip_share` by the entries of the tables, :data:`_S3_BY`, so
  that S3b's cells, told apart by their native levels, have rows of their
  own.
  """
  out = {"s3_clip_share": clip_share(collected, "s3", by=_S3_BY)}
  trimmed, corrected = _trimmed(collected, scores, masses)
  if trimmed.empty:
    out["table_s3_unclipped"] = pd.DataFrame(columns=["table"])
    return out
  native = trimmed[trimmed["native_levels"] == "native"]
  tables = _s3_comparisons(native, trimmed, corrected, paper_vine)
  frames = [
    frame.assign(table=name)
    for name, frame in tables.items()
    if not frame.empty
  ]
  out["table_s3_unclipped"] = (
    pd.concat(frames, ignore_index=True)
    if frames
    else pd.DataFrame(columns=["table"])
  )
  return out


#: The quantities of the recal tables: the arm, then each paired difference
#: as ``(name, minuend, subtrahend)``.
_RECAL = "recal"
_RECAL_PAIRS: tuple[tuple[str, str, str], ...] = (
  ("chain - recal", "chain", _RECAL),
  ("vine - recal", "vine", _RECAL),
  ("recal - independence", _RECAL, INDEPENDENCE),
)
#: The quantities read only where every cell of a ``d`` holds recal.
_RECAL_QUANTITIES: tuple[str, ...] = (
  _RECAL,
  *(name for name, _, _ in _RECAL_PAIRS),
)


def _recal_dims(native: pd.DataFrame) -> list[object]:
  """The ``d`` whose cells all hold recal; a warning for each partial one.

  Where only some cells of a ``d`` hold recal, its entries and the gains
  over it would be read off fewer series than the other arms' at the same
  ``d``, so that ``d`` is left out, with a warning naming how many cells
  hold it.
  """
  holding = native.groupby("d")["cell"].nunique()
  with_recal = native[native["arm"] == _RECAL].groupby("d")["cell"].nunique()
  kept: list[object] = []
  for d, cells in holding.items():
    held = int(with_recal.get(d, 0))
    if held == cells:
      kept.append(d)
    elif held:
      logger.warning(
        "S3 at d = %s: recal is left out of the recal tables; %d of its %d "
        "cells hold it",
        d,
        held,
        cells,
      )
  return kept


#: S3's one-direction and order-mixture vines, read with ``--arm
#: vine-onedir`` and ``--arm vine-orders``.
_S3_DENSITIES: tuple[str, ...] = (
  f"vine{ONEDIR_SUFFIX}",
  f"vine{ORDERS_SUFFIX}",
)
#: S3's constant copulas: on the fitted transforms, and on the recalibrated
#: ones (``constant-recal-*``), whose density is recal's times ``c(V)``.
_S3_CONSTANTS: tuple[str, ...] = (
  "constant-vine",
  "constant-gaussian",
  "constant-tll-vine",
  "constant-recal-vine",
  "constant-recal-gaussian",
)
#: The arms whose divergences S3's per-series quantities hold.
_S3_ARMS: tuple[str, ...] = (
  "chain",
  "vine",
  *_S3_DENSITIES,
  _RECAL,
  INDEPENDENCE,
  *_S3_CONSTANTS,
)


def _s3_pairs(paper_vine: str) -> tuple[tuple[str, str, str], ...]:
  """S3's paired comparisons with the paper's vine, ``vine-<paper_vine>``.

  The chain less the paper's vine, each constant copula less the chain
  and less the paper's vine, and the independence copula and recal alike,
  as ``(name, minuend, subtrahend)``: a
  constant copula less a conditional arm is positive where the conditional
  arm is the closer to the truth. On the recalibrated transforms it is
  what varying dependence adds once the margins are repaired.
  """
  vine = f"vine{paper_suffix(paper_vine)}"
  return (
    (f"chain - {vine}", "chain", vine),
    *(
      (f"{constant} - {arm}", constant, arm)
      for constant in _S3_CONSTANTS
      for arm in ("chain", vine)
    ),
    *(
      (f"{reference} - {arm}", reference, arm)
      for reference in (INDEPENDENCE, _RECAL)
      for arm in ("chain", vine)
    ),
  )


def _s3_units(
  native: pd.DataFrame,
  kept: Collection[object],
  paper_vine: str = PAPER_VINE,
) -> pd.DataFrame:
  """Each series' arms and paired differences, one row per quantity.

  One row per series, backend, ``L``, metric and ``quantity``: the arms'
  divergences (:data:`_S3_ARMS`), then each paired difference of
  :data:`_RECAL_PAIRS` and :func:`_s3_pairs` whose two arms the series
  holds. Recal and the gains over it are kept only at the ``d`` in
  ``kept``.
  """
  frame = native[native["arm"].isin(_S3_ARMS)]
  if frame.empty:
    return pd.DataFrame()
  wide, keys = _series_wide(frame)
  pairs = _s3_pairs(paper_vine)
  for name, minuend, subtrahend in (*_RECAL_PAIRS, *pairs):
    wide[name] = (
      wide[minuend] - wide[subtrahend]
      if {minuend, subtrahend} <= set(wide.columns)
      else np.nan
    )
  quantities = [
    *(arm for arm in _S3_ARMS if arm in wide.columns),
    *(name for name, _, _ in (*_RECAL_PAIRS, *pairs)),
  ]
  long = wide.melt(
    id_vars=keys, value_vars=quantities, var_name="quantity"
  ).dropna(subset=["value"])
  recal = long["quantity"].isin(_RECAL_QUANTITIES)
  return cast("pd.DataFrame", long[~recal | long["d"].isin(kept)])


def _s3_constant(
  units: pd.DataFrame, paper_vine: str = PAPER_VINE
) -> dict[str, pd.DataFrame]:
  """The quantities of :func:`_s3_pairs`, by ``L`` and pooled over it."""
  names = [name for name, _, _ in _s3_pairs(paper_vine)]
  long = units[units["quantity"].isin(names)] if not units.empty else units
  if long.empty:
    return {}
  by = ("d", "context_length", "native_levels", "backend", "metric", "quantity")
  pooled = _pool_lengths(long, ("backend", "quantity"))
  pooled_by = [b for b in by if b != "context_length"]
  out = {
    "table_s3a_constant": describe(long, by),
    "table_s3a_constant_pooled": describe(pooled, pooled_by),
  }
  for table in out.values():
    table["beyond_2se"] = table["mean"].abs() > 2.0 * table["se"]
  return out


def _pool_lengths(long: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
  """Each series averaged over its ``L``, kept only with every one.

  A series enters with every ``L`` the frame holds, so that each pooled
  entry weighs the lengths alike; ``by`` names the columns that, with the
  series, identify an entry.
  """
  series = [
    k
    for k in _present(long, (*_UNIT, "metric", "pit_folds", "native_levels"))
    if k not in by
  ]
  groups = [*series, *_present(long, by)]
  lengths = long.groupby(groups, dropna=False)["context_length"].transform(
    "nunique"
  )
  complete = long[lengths == long["context_length"].nunique()]
  return cast(
    "pd.DataFrame",
    complete.groupby(groups, as_index=False, dropna=False)["value"].mean(),
  )


def _series_wide(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
  """One row per series, backend, ``L`` and metric; a column per arm."""
  unit = _pairing("backend", "pit_folds", "context_length", "native_levels")
  keys = _present(frame, unit)
  wide = (
    frame.groupby([*keys, "arm"], dropna=False)["value"]
    .mean()
    .unstack("arm")
    .reset_index()
  )
  return cast("pd.DataFrame", wide), keys


#: The vine's quantities read raw and renormalized, as ``(name, minuend,
#: subtrahend)``; the subtrahend ``None`` reads the arm itself.
_VINE_QUANTITIES: tuple[tuple[str, str, str | None], ...] = (
  ("vine", "vine", None),
  ("vine - recal", "vine", _RECAL),
  ("chain - vine", "chain", "vine"),
  ("independence - vine", INDEPENDENCE, "vine"),
)


def _s3_mass_units(
  native: pd.DataFrame,
  masses: Mapping[str, pd.DataFrame],
  kept: Collection[object],
) -> pd.DataFrame:
  """Each series' vine quantities in every version, one row per quantity.

  A corrected version reads the arms of :func:`mass_tables`' table, so a
  series whose vine mass is not estimable has no corrected row; ``cv``
  gives every quantity, ``plain`` only ``chain - vine``, where both arms'
  plain masses share their sampling error. ``vine - recal`` is kept only
  at the ``d`` in ``kept``.
  """
  frames: list[pd.DataFrame] = []
  for version, name in _MASS_VERSIONS:
    frame = native if name is None else masses.get(name)
    if frame is None:
      continue
    frame = frame[frame["arm"].isin(_S3_ARMS)]
    if frame.empty or "vine" not in set(frame["arm"]):
      continue
    wide, keys = _series_wide(frame)
    names = []
    for quantity, minuend, subtrahend in _VINE_QUANTITIES:
      if minuend not in wide or (
        subtrahend is not None and subtrahend not in wide
      ):
        continue
      if version == "plain" and quantity != "chain - vine":
        continue
      base = 0.0 if subtrahend is None else wide[subtrahend]
      wide[quantity] = wide[minuend] - base
      names.append(quantity)
    long = wide.melt(id_vars=keys, value_vars=names, var_name="quantity")
    frames.append(long.dropna(subset=["value"]).assign(version=version))
  if not frames:
    return pd.DataFrame()
  long = pd.concat(frames, ignore_index=True)
  recal = long["quantity"] == "vine - recal"
  return cast("pd.DataFrame", long[~recal | long["d"].isin(kept)])


def _s3_vine_mass(units: pd.DataFrame) -> dict[str, pd.DataFrame]:
  """The vine's quantities raw and renormalized, by ``L`` and pooled."""
  if units.empty:
    return {}
  by = ("d", "context_length", "native_levels", "backend", "metric", "quantity")
  pooled_by = [b for b in by if b != "context_length"]
  pooled = _pool_lengths(units, ("backend", "quantity", "version"))
  return {
    "table_s3a_stored_vine_mass": _withhold(
      describe(units, (*by, "version")), by
    ),
    "table_s3a_stored_vine_mass_pooled": _withhold(
      describe(pooled, (*pooled_by, "version")), pooled_by
    ),
  }


def _s3_length(
  native: pd.DataFrame, masses: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
  """The longest context length less the shortest, paired by series.

  Every arm's joint divergence, the vine's also on its renormalized
  density, and the margins' summed divergence (:func:`_margin_kl`), each
  differenced within one series, backend and set of native levels.
  """
  frames: list[pd.DataFrame] = []
  for version, name in _MASS_VERSIONS:
    frame = native if name is None else masses.get(name)
    if frame is None:
      continue
    arms = _S3_ARMS if name is None else ("vine",)
    frame = frame[frame["arm"].isin(arms) & (frame["metric"] == "kl")]
    frames.append(frame.assign(quantity=frame["arm"], version=version))
  margins = _margin_kl(native)
  if not margins.empty:
    frames.append(
      margins.assign(quantity="margins", version="raw", metric="kl")
    )
  long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
  by = ("d", "native_levels", "backend", "metric", "quantity")
  if long.empty or long["context_length"].nunique() < 2:
    return pd.DataFrame(columns=[*by, "version", "units", "mean", "se"])
  lengths = sorted(long["context_length"].unique())
  short, longest = lengths[0], lengths[-1]
  # Each cell is read at its full test design (full_scores), so n_test is
  # no key: a series pairs its two cells whatever size each recorded.
  keys = _present(
    long, (*_UNIT, "metric", "backend", "pit_folds", "native_levels")
  )
  wide = (
    long.groupby(
      [*keys, "quantity", "version", "context_length"], dropna=False
    )["value"]
    .mean()
    .unstack("context_length")
  )
  diff = (wide[longest] - wide[short]).dropna().rename("value").reset_index()
  table = describe(diff, (*by, "version"))
  groups = _present(diff, (*by, "version"))
  negative = (
    diff.assign(negative=diff["value"] < 0)
    .groupby(groups, as_index=False, dropna=False)["negative"]
    .sum()
  )
  table = table.merge(negative, on=groups, how="left")
  table = _withhold(table, by)
  return table.assign(long_length=longest, short_length=short)


def _s3_recal(units: pd.DataFrame) -> dict[str, pd.DataFrame]:
  """Tables S3-a's recal rows: the arm and the gains over it, by L and pooled.

  Each series' four arms are paired within one backend, ``L`` and metric:
  the chain and the vine on the backend's own transforms, the recalibrated
  independence copula and the independence copula. Pooled, a series
  averages its values over the ``L`` it has, and enters only with every
  ``L`` the table holds, so that each pooled entry weighs the lengths
  alike. Only the ``d`` whose cells all hold recal enter
  (:func:`_recal_dims`).
  """
  if units.empty:
    return {}
  long = units[units["quantity"].isin(_RECAL_QUANTITIES)]
  if long.empty:
    return {}
  by = ("d", "context_length", "native_levels", "backend", "metric", "quantity")
  pooled = _pool_lengths(long, ("backend", "quantity"))
  pooled_by = [b for b in by if b != "context_length"]
  return {
    "table_s3a_recal": describe(long, by),
    "table_s3a_recal_pooled": describe(pooled, pooled_by),
  }


def _s3_backends(units: pd.DataFrame) -> dict[str, pd.DataFrame]:
  """The reference backend less each other backend, paired by series.

  Every quantity of :func:`_s3_units` -- each arm's divergence and each
  gain over recal, joint (``kl``, at the fitted transforms) and copula
  (``copula_kl``, at the true ones) -- is differenced between S3's
  reference backend, TimesFM, and each other backend within one series,
  ``L`` and metric, so that the series' level, shared by the backends,
  drops out of the error. Pooled, a series averages its two ``L`` first.
  """
  reference = str(REFERENCES["s3"]["backend"])
  if units.empty or reference not in set(units["backend"]):
    return {}
  frames = {}
  for name, frame in (
    ("table_s3a_backends", units),
    (
      "table_s3a_backends_pooled",
      _pool_lengths(units, ("backend", "quantity")),
    ),
  ):
    keys = _present(
      frame,
      (*_UNIT, "pit_folds", "context_length", "native_levels", "metric"),
    )
    keys.append("quantity")
    wide = frame.pivot_table(
      index=keys, columns="backend", values="value", aggfunc="first"
    )
    rows = []
    for backend in wide.columns:
      if backend == reference:
        continue
      diff = (wide[reference] - wide[backend]).dropna().rename("value")
      rows.append(diff.reset_index().assign(backend=backend))
    if not rows:
      continue
    diffs = pd.concat(rows, ignore_index=True)
    by = _present(
      diffs,
      ("d", "context_length", "native_levels", "backend", "metric", "quantity"),
    )
    frames[name] = describe(diffs, by).assign(reference=reference)
  return frames


def _s3_margins(collected: Collected, native: pd.DataFrame) -> pd.DataFrame:
  """Table S3-b: summed and per-variable margin divergences, PIT spreads."""
  by = ("d", "context_length", "backend")
  summed = describe(_margin_kl(native), by).assign(variable="sum")
  frames: list[pd.DataFrame] = [summed]
  cells = collected.tables.get("cells", pd.DataFrame())
  keys = (
    cells.loc[cells["native_levels"] == "native", "cell"]
    if not cells.empty
    else pd.Series(dtype=str)
  )
  per_variable = _points_margins(collected, keys)
  if not per_variable.empty:
    axes = cells[[*_present(cells, ("cell", *_CELL_AXES)), "rep"]]
    per_variable = per_variable.merge(axes, on="cell")
    for column in ("margin_kl", "test_pit_sd"):
      part = describe(per_variable, (*by, "variable"), column)
      frames.append(part.assign(quantity=column))
  pits = collected.tables.get("pits", pd.DataFrame())
  if not pits.empty and "native_levels" in pits.columns:
    pits = pits[pits["native_levels"] == "native"]
    frames.append(
      describe(pits, (*by, "variable"), "sd").assign(quantity="pit_sd")
    )
  frames[0] = frames[0].assign(quantity="margin_kl")
  return pd.concat(frames, ignore_index=True)


#: The quantities of the S3 split of a joint divergence, in table order.
_SPLIT = ("joint_kl", "margin_kl", "copula_kl_fitted", "copula_kl_true")


def _split_units(collected: Collected, scores: pd.DataFrame) -> pd.DataFrame:
  """Each arm's joint divergence split into margins and copula, per unit.

  Every arm of a cell shares its margins, whose divergence is the
  independence arm's joint less copula divergence; the rest of an arm's
  joint divergence is its copula's at the fitted transforms, and may be
  negative. The copula's divergence at the true transforms is reported
  beside it.
  """
  if scores.empty:
    return pd.DataFrame()
  keys = _present(scores, ("cell", *_CELL_AXES, "rep"))
  wide = (
    scores.groupby([*keys, "arm", "metric"], dropna=False)["value"]
    .mean()
    .unstack("metric")
    .reset_index()
  )
  if "kl" not in wide or "copula_kl" not in wide:
    return pd.DataFrame()
  margins = _margin_kl(scores).rename(columns={"value": "margin_kl"})
  wide = wide.merge(margins[[*keys, "margin_kl"]], on=keys, how="left")
  wide = wide.rename(columns={"kl": "joint_kl", "copula_kl": "copula_kl_true"})
  wide["copula_kl_fitted"] = wide["joint_kl"] - wide["margin_kl"]
  per_variable = _points_margins(collected, wide["cell"].drop_duplicates())
  if not per_variable.empty:
    by_variable = (
      per_variable.set_index(["cell", "variable"])["margin_kl"]
      .unstack("variable")
      .rename(columns=lambda j: f"margin_kl_{j}")
    )
    wide = wide.merge(by_variable, left_on="cell", right_index=True, how="left")
    columns = list(by_variable.columns)
    wide["margin_kl_vars"] = wide[columns].sum(axis=1, min_count=1)
  return cast("pd.DataFrame", wide)


def _describe_split(units: pd.DataFrame) -> pd.DataFrame:
  """Mean and error over series of every quantity of the split."""
  if units.empty:
    return pd.DataFrame()
  by = _present(
    units, ("d", "context_length", "native_levels", "backend", "arm")
  )
  values = [
    *_SPLIT,
    *sorted(c for c in units.columns if c.startswith("margin_kl_")),
  ]
  out = cast(
    "pd.DataFrame",
    units.groupby(by, as_index=False, dropna=False).size(),
  ).rename(columns={"size": "units"})
  for value in values:
    part = describe(units, by, value)[[*by, "mean", "se"]]
    part = part.rename(columns={"mean": value, "se": f"{value}_se"})
    out = out.merge(part, on=by, how="left")
  return out


#: The backends, context lengths and series A1's backend rule is taken over.
A1_RULE_BACKENDS: tuple[str, ...] = ("timesfm", "timestral", "tsicl")
A1_RULE_LENGTHS: tuple[int, ...] = (365, 730)
A1_RULE_REPS: tuple[int, ...] = tuple(range(3, 13))
#: The dimension of A1, the only one the rule reads.
A1_RULE_D = 3
#: The card whose whole-cell wall times order the backends by speed: the one
#: A1 runs on.
A1_RULE_DEVICE = "NVIDIA GeForce RTX 3080"


def a1_backend_choice(
  collected: Collected, native: pd.DataFrame
) -> pd.DataFrame:
  """The plan's rule for A1's backend, applied to the S3 cells there are.

  Among the backends whose joint KL is within one paired standard error of
  the best, the rule takes the fastest: the least mean whole-cell wall
  time on :data:`A1_RULE_DEVICE`, the mean over ``L`` of each ``L``'s mean
  over the cells run there, or, for a backend with no such cell at some
  ``L``, the least wall time per forecast row over all its cells. A unit is one
  backend, ``L`` and series at d = 3; its joint KL is the mean of the chain
  and vine mixtures at their reported ``K``. Each series' value for a
  backend averages its units over both ``L``, and each backend is paired
  with the best over the series. The verdict is given only once all
  ``len(A1_RULE_BACKENDS) * len(A1_RULE_LENGTHS) * len(A1_RULE_REPS)``
  units are in.

  Parameters
  ----------
  collected : Collected
      S3's cells, for their timing rows.
  native : pandas.DataFrame
      :func:`full_scores` of the cells on every native level.

  Returns
  -------
  pandas.DataFrame
      One row per backend: ``units`` (backend, ``L`` and series),
      ``kl_mean``, ``diff_mean`` and ``diff_se`` against the best,
      ``seconds_per_row`` -- the cells' wall time over their rows, training
      and test, on any device --, ``device`` (:data:`A1_RULE_DEVICE`),
      ``cells_<L>`` and ``minutes_per_cell_<L>`` -- the cells run there at
      each ``L`` and their mean wall time --, ``minutes_per_cell``, their
      mean over ``L``, ``within_one_se``, ``chosen`` (``None`` while the
      verdict is withheld) and ``verdict``, one line for the table.
  """
  joint = native[
    (native["metric"] == "kl")
    & native["decomposition"].isin(["chain", "vine"])
    & (native["d"] == A1_RULE_D)
    & native["backend"].isin(A1_RULE_BACKENDS)
    & native["context_length"].isin(A1_RULE_LENGTHS)
    & native["rep"].isin(A1_RULE_REPS)
  ]
  if joint.empty:
    return pd.DataFrame()
  unit = ["backend", "context_length", "dgp", "rep"]
  arms = joint.groupby(unit, as_index=False).agg(
    value=("value", "mean"), arms=("decomposition", "nunique")
  )
  units = arms[arms["arms"] == 2]
  expected = len(A1_RULE_BACKENDS) * len(A1_RULE_LENGTHS) * len(A1_RULE_REPS)
  per_series = cast(
    "pd.DataFrame",
    units.groupby(["backend", "dgp", "rep"], as_index=False)["value"].mean(),
  )
  means = per_series.groupby("backend")["value"].mean()
  best = str(means.idxmin())
  wide = per_series.set_index(["dgp", "rep", "backend"])["value"].unstack(
    "backend"
  )
  costs = cell_costs(collected)
  cells = collected.tables.get("cells", pd.DataFrame())
  rows: list[dict[str, object]] = []
  for backend, mean in means.items():
    diff = (wide[backend] - wide[best]).dropna()
    se = (
      float(diff.std(ddof=1) / math.sqrt(len(diff)))
      if len(diff) > 1
      else math.nan
    )
    gap = float(diff.mean()) if len(diff) else math.nan
    rows.append(
      {
        "backend": backend,
        "units": int(units["backend"].eq(backend).sum()),
        "kl_mean": float(mean),
        "diff_mean": gap,
        "diff_se": se,
        "seconds_per_row": _seconds_per_row(costs, cells, str(backend)),
        "within_one_se": backend == best
        or (bool(np.isfinite(se)) and gap <= se),
      }
    )
  table = pd.DataFrame(rows)
  table = table.merge(_device_minutes(costs), on="backend", how="left")
  table["device"] = A1_RULE_DEVICE
  if len(units) < expected:
    table["chosen"] = None
    table["verdict"] = (
      f"verdict withheld: {len(units)} of {expected} backend x L x rep units"
    )
    return table
  eligible = table[table["within_one_se"]]
  timed = bool(eligible["minutes_per_cell"].notna().all())
  fastest = eligible.sort_values(
    "minutes_per_cell" if timed else "seconds_per_row",
    kind="stable",
    na_position="last",
  )
  chosen = str(fastest["backend"].iloc[0])
  table["chosen"] = table["backend"] == chosen
  speed = f"per cell on the {A1_RULE_DEVICE}" if timed else "per row"
  table["verdict"] = (
    f"{chosen}: the fastest {speed} within one paired SE of the best, {best}"
  )
  return table


def _device_minutes(costs: pd.DataFrame) -> pd.DataFrame:
  """Each backend's mean whole-cell minutes on the rule's card, by ``L``.

  One row per backend: ``cells_<L>`` and ``minutes_per_cell_<L>`` for each
  of :data:`A1_RULE_LENGTHS`, and ``minutes_per_cell``, the mean over them,
  ``nan`` unless every ``L`` has a cell run on :data:`A1_RULE_DEVICE`
  alone. Only S3's own cells count, on every native level.
  """
  columns = [
    "backend",
    *(
      f"{name}_{length}"
      for length in A1_RULE_LENGTHS
      for name in ("cells", "minutes_per_cell")
    ),
    "minutes_per_cell",
  ]
  if costs.empty or "context_length" not in costs.columns:
    return pd.DataFrame(columns=columns)
  mine = _native(
    costs[
      (costs["device_name"] == A1_RULE_DEVICE)
      & (costs["d"] == A1_RULE_D)
      & costs["context_length"].isin(A1_RULE_LENGTHS)
    ]
  )
  if mine.empty:
    return pd.DataFrame(columns=columns)
  stats = mine.groupby(["backend", "context_length"])["seconds"].agg(
    ["size", "mean"]
  )
  backends = sorted(set(costs["backend"]))
  lengths = list(A1_RULE_LENGTHS)
  size = stats["size"].unstack("context_length")
  size = size.reindex(index=backends, columns=lengths).fillna(0).astype(int)
  mean = stats["mean"].unstack("context_length") / 60.0
  mean = mean.reindex(index=backends, columns=lengths)
  out = pd.DataFrame(index=pd.Index(backends, name="backend"))
  for length in lengths:
    out[f"cells_{length}"] = size[length]
    out[f"minutes_per_cell_{length}"] = mean[length]
  out["minutes_per_cell"] = mean.mean(axis=1, skipna=False)
  return cast("pd.DataFrame", out.reset_index()[columns])


def _native(frame: pd.DataFrame) -> pd.DataFrame:
  """The rows of cells on every native level, where the frame says."""
  if "native_levels" not in frame.columns:
    return frame
  return cast("pd.DataFrame", frame[frame["native_levels"] == "native"])


def _seconds_per_row(
  costs: pd.DataFrame, cells: pd.DataFrame, backend: str
) -> float:
  """A backend's wall time over its rows, training and test, at d = 3.

  Only S3's own cells count, on every native level: a quantile-grid cell
  (S3b) forecasts fewer levels, so it would make its backend look faster.
  """
  if costs.empty or cells.empty:
    return math.nan
  mine = _native(
    cells[(cells["backend"] == backend) & (cells["d"] == A1_RULE_D)]
  )
  rows = (mine["n"].astype(float) + mine["n_test"].astype(float)).sum()
  spent = costs.loc[costs["cell"].isin(mine["cell"]), "seconds"].sum()
  return float(spent / rows) if rows else math.nan


#: Table S4-a's three trainings at ``k = 1`` of each decomposition, by
#: decomposition and name: the part they are read from, the arm's label and
#: the cell's ``pit_folds``. The in-sample vine is the S4 cells' own; S1's
#: ``vine-folds10`` fits its copula on 10 folds of transforms from margins
#: fitted on 5; the extra run fits both on 5 folds. The chain reads the
#: margins' transforms alone, which the 10-fold training leaves at 5 folds,
#: so its ``folds10`` is S1's own chain, from the cells the vine's is read
#: from, and ``folds5 - folds10`` sets two fits of one training side by side.
S4A_TRAININGS: dict[str, dict[str, tuple[str, str, int]]] = {
  "vine": {
    "insample": ("pit", "vine", 1),
    "folds10": ("s1", "vine-folds10", 5),
    "folds5": ("pit5", "vine", 5),
  },
  "chain": {
    "insample": ("pit", "chain", 1),
    "folds10": ("s1", "chain", 5),
    "folds5": ("pit5", "chain", 5),
  },
}

#: The names of S4-a's trainings, the same for every decomposition.
_S4A_NAMES: tuple[str, ...] = ("insample", "folds10", "folds5")
#: The trainings read from S4's own runs, whose units are S4-a's: S1's
#: cells, at axes the runs do not cover too, are read where they match one.
_S4A_OWN: tuple[str, ...] = ("insample", "folds5")

#: Table S4-a's comparisons, each a training less another, paired by unit.
#: The other two trainings are each set against 10 folds, the paper's, and
#: in-sample against 5 folds too.
S4A_COMPARISONS: tuple[tuple[str, str], ...] = (
  ("insample", "folds5"),
  ("insample", "folds10"),
  ("folds5", "folds10"),
)

#: What a training's row is matched on across S4-a's three sources: the
#: decomposition, the cell's axes but its ``pit_folds``, its replicate and
#: its test design.
_S4A_MATCH: tuple[str, ...] = (
  "decomposition",
  "setting",
  "dgp",
  "d",
  "n",
  "backend",
  "rep",
  "n_test",
)

#: The entries of Table S4-a.
_S4A_GROUP: tuple[str, ...] = ("decomposition", "dgp", "d", "n", "backend")


def _reads_as(collected: Collected, label: str, d: int) -> str | None:
  """The label an arm's rows carry once read, or ``None`` if left out.

  An adopted training reads as its decomposition; where the part and ``d``
  adopt another training of the same decomposition, the arm is not read.
  """
  base = label.partition("-")[0]
  part = collected.labels()[0] if not collected.sources.empty else None
  adopted = collected.adopted(base, d, part) if base in ADOPTABLE else None
  if adopted is None:
    return label
  return base if adopted == label else None


def _s4a_rows(parts: Mapping[str, Collected], suffix: str = "") -> pd.DataFrame:
  """Each training's ``k = 1`` rows of each decomposition on its backend.

  Each arm is picked by its label as read: S1's ``vine-folds10`` reads as
  ``vine`` where S1's part adopts it, and the in-sample and 5-fold parts'
  own ``vine`` as itself, so S4-a sets the three side by side whatever the
  collection adopts. With a ``suffix``, the paper's vine's (such as
  ``-onedir``), each vine training is read as that output of the arm,
  such as S1's ``vine-folds10-onedir`` and the in-sample part's
  ``vine-onedir``, where the arm itself is read. Every row's
  ``decomposition`` is then the one of :data:`S4A_TRAININGS` it was
  picked for, and ``read_as`` the label its cell's tables read it under.
  """
  frames: list[pd.DataFrame] = []
  for decomposition, trainings in S4A_TRAININGS.items():
    for training, (label, arm, folds) in trainings.items():
      part = parts.get(label)
      if part is None:
        continue
      scores = _top(part.tables.get("scores", pd.DataFrame()))
      if scores.empty:
        continue
      read = {d: _reads_as(part, arm, int(d)) for d in scores["d"].unique()}
      if suffix and decomposition in ADOPTABLE:
        read = {d: None if r is None else arm + suffix for d, r in read.items()}
      picked = scores[
        (scores["decomposition"] == scores["d"].map(read))
        & (scores["copula_backend"] == scores["backend"])
        & (scores["pit_folds"] == folds)
        & (scores["k"] == 1)
      ]
      frames.append(
        picked.assign(
          decomposition=decomposition,
          training=training,
          read_as=picked["decomposition"],
        )
      )
  if not frames:
    return pd.DataFrame()
  return pd.concat(frames, ignore_index=True)


#: The largest ``d`` S4-a's 5-fold run fits each backend at, as
#: ``configs/study_s4_pit5.toml``'s ``backend_max_d`` says: a unit above it
#: has no 5-fold training by design, rather than a missing one.
S4A_FOLDS5_MAX_D: Mapping[str, int] = MappingProxyType({"nori": 5})

#: A unit's state in one of S4-a's trainings, in ``table_s4a_units``.
HELD, MISSING, NOT_RUN = "held", "missing", "not run"
#: The ``status`` of an S4-a entry that lacks a unit it should hold.
INCOMPLETE = "incomplete"


def _s4a_units(rows: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
  """Each unit an S4 run holds, with its state in every training.

  The state is that of ``rows``, the arms the tables read. A unit is one
  whose S4 cell holds them or the vine as ``stored``, so that a unit whose
  cell lacks the paper's vine is listed as missing it.
  """
  match = list(_S4A_MATCH)
  both = pd.concat([rows, stored], ignore_index=True)
  own = both[both["training"].isin(_S4A_OWN)]
  units = cast("pd.DataFrame", own[match].drop_duplicates())
  units = units.reset_index(drop=True)
  limit = units["backend"].map(dict(S4A_FOLDS5_MAX_D))
  planned = limit.isna() | (units["d"] <= limit)
  for training in _S4A_NAMES:
    has = rows.loc[rows["training"] == training, match].drop_duplicates()
    units = units.merge(has.assign(**{training: HELD}), on=match, how="left")
    units[training] = units[training].fillna(MISSING)
  units["folds5"] = units["folds5"].where(
    planned | (units["folds5"] == HELD), NOT_RUN
  )
  return units


#: The tables a declared fallback (``--paper-vine-fallback``) may apply to.
FALLBACK_TABLES: tuple[str, ...] = ("s4a",)


def _s4a_fallback_rows(
  parts: Mapping[str, Collected], suffix: str, fallback: str
) -> pd.DataFrame:
  """S4-a's rows, each vine unit read as the paper's vine or the fallback.

  A unit (:data:`_S4A_MATCH`) reads the paper's vine, ``suffix``, where it
  holds it in every training it holds the fallback in, and the fallback
  vine in all of them otherwise, so no comparison sets one vine against
  the other. ``vine_kind`` names the vine each vine row read; the chain's
  rows have none.
  """
  paper = _s4a_rows(parts, suffix)
  other = _s4a_rows(parts, fallback)
  if paper.empty and other.empty:
    return paper
  match = list(_S4A_MATCH)
  vine = (
    paper["decomposition"].isin(ADOPTABLE)
    if not paper.empty
    else pd.Series(dtype=bool)
  )
  chain = (
    paper[~vine]
    if not paper.empty
    else other[~other["decomposition"].isin(ADOPTABLE)]
  )
  paper = paper[vine] if not paper.empty else paper
  other = (
    other[other["decomposition"].isin(ADOPTABLE)] if not other.empty else other
  )

  def held(frame: pd.DataFrame, name: str) -> pd.Series:
    if frame.empty:
      return pd.Series(dtype=object, name=name)
    sets = frame.groupby(match, dropna=False)["training"].agg(frozenset)
    return cast("pd.Series", sets.rename(name))

  both = pd.concat([held(paper, "paper"), held(other, "other")], axis=1)
  reads = [
    isinstance(mine, frozenset)
    and (not isinstance(theirs, frozenset) or mine >= theirs)
    for mine, theirs in zip(both["paper"], both["other"], strict=True)
  ]
  units = both.index.to_frame(index=False).assign(_paper=reads)
  name, other_name = suffix[1:], fallback[1:]
  frames = [chain.assign(vine_kind=None)]
  for frame, keep, kind in ((paper, True, name), (other, False, other_name)):
    if frame.empty:
      continue
    marked = frame.merge(units, on=match, how="left")
    chosen = marked[marked["_paper"].eq(keep)].drop(columns="_paper")
    frames.append(chosen.assign(vine_kind=kind))
  return cast("pd.DataFrame", pd.concat(frames, ignore_index=True))


def s4a_fallback_units(rows: pd.DataFrame, fallback: str) -> pd.DataFrame:
  """The vine units of Table S4-a that read the fallback vine.

  Parameters
  ----------
  rows : pandas.DataFrame
      The rows of :func:`_s4a_fallback_rows`, with ``vine_kind``.
  fallback : str
      The fallback vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  pandas.DataFrame
      One row per unit (:data:`_S4A_MATCH`): ``trainings``, those it
      holds in the fallback vine, and ``vine_kind``.
  """
  match = list(_S4A_MATCH)
  if rows.empty or "vine_kind" not in rows.columns:
    return pd.DataFrame(columns=[*match, "trainings", "vine_kind"])
  fell = rows[rows["vine_kind"] == fallback]
  table = (
    fell.groupby(match, dropna=False)["training"]
    .agg(lambda t: ",".join(sorted(set(t))))
    .rename("trainings")
    .reset_index()
    .assign(vine_kind=fallback)
  )
  return cast("pd.DataFrame", table.sort_values(match).reset_index(drop=True))


def _s4a_paired(states: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
  """Two trainings' rows side by side, ``diff`` the left's less the right's.

  On the units and metrics both hold.
  """
  match = [*_S4A_MATCH, "metric"]
  columns = [*match, "cell", "read_as", "value"]
  paired = states.loc[states["training"] == left, columns].merge(
    states.loc[states["training"] == right, columns],
    on=match,
    suffixes=("_left", "_right"),
  )
  diff = paired["value_left"] - paired["value_right"]
  return cast("pd.DataFrame", paired.assign(diff=diff))


def _s4a_ratios(
  parts: Mapping[str, Collected], rows: pd.DataFrame
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]:
  """Each joint row's first member's log ratios and clip flags.

  By part, cell and label as read; :func:`first_member_ratios` of the arms
  of ``rows``, which :func:`_s4a_rows` picked.
  """
  joint = rows[rows["metric"] == "kl"]
  source = [
    S4A_TRAININGS[str(decomposition)][str(training)][0]
    for decomposition, training in zip(
      joint["decomposition"], joint["training"], strict=True
    )
  ]
  joint = joint.assign(decomposition=joint["read_as"], source=source)
  out: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
  for label, arms in joint.groupby("source", sort=True):
    read = first_member_ratios(parts[str(label)], arms)
    out.update(
      {(str(label), cell, arm): held for (cell, arm, _), held in read.items()}
    )
  return out


def _s4a_unclipped(
  paired: pd.DataFrame,
  ratios: Mapping[tuple[str, str, str], tuple[np.ndarray, np.ndarray]],
  left: str,
  right: str,
) -> pd.DataFrame:
  """The joint rows of ``paired`` without the test points either cell clipped.

  A pair's two cells fit their own margins, so each clips points of its
  own; both sides drop them all, and stay on one design of ``n_kept``
  points. A pair without the transforms of both cells is left out.
  """
  joint = paired[paired["metric"] == "kl"]
  rows: list[dict[object, object]] = []
  for row in joint.to_dict(orient="records"):
    trainings = S4A_TRAININGS[str(row["decomposition"])]
    a, b = (
      ratios.get(
        (
          trainings[training][0],
          str(row[f"cell_{side}"]),
          str(row[f"read_as_{side}"]),
        )
      )
      for training, side in ((left, "left"), (right, "right"))
    )
    if a is None or b is None:
      continue
    keep = ~(a[1] | b[1])
    if not keep.any():
      continue
    sides = [float(-ratio[keep].mean()) for ratio in (a[0], b[0])]
    rows.append(
      {
        **row,
        "value_left": sides[0],
        "value_right": sides[1],
        "diff": sides[0] - sides[1],
        "n_kept": int(keep.sum()),
      }
    )
  return pd.DataFrame(rows, columns=[*joint.columns, "n_kept"])


def _s4a_comparison(
  paired: pd.DataFrame,
  units: pd.DataFrame,
  metrics: Collection[str],
  left: str,
  right: str,
) -> pd.DataFrame:
  """One comparison's entries, an entry that lacks a unit withheld.

  ``units`` is :func:`_s4a_units`. An entry keeps the units it holds, and
  those it lacks, as ``not_run``, by design, and ``missing``, which should
  be there. Where any is ``missing``, its means and errors are blank and
  its ``status`` reads ``incomplete``, so a partial entry cannot read as a
  finished one.
  """
  group = list(_S4A_GROUP)
  by = [*group, "metric"]
  by_design = (units[[left, right]] == NOT_RUN).any(axis=1)
  counts = (
    units[group]
    .assign(not_run=by_design, missing=~by_design)
    .groupby(group, as_index=False)[["not_run", "missing"]]
    .sum()
  )
  table = counts.merge(pd.DataFrame({"metric": list(metrics)}), how="cross")
  shown = ["mean", "se", "left_mean", "right_mean"]
  sizes = ["n_test", "n_kept"] if "n_kept" in paired.columns else []
  if paired.empty:
    table = table.assign(units=0, **dict.fromkeys([*shown, *sizes], math.nan))
  else:
    sides = {
      "left_mean": ("value_left", "mean"),
      "right_mean": ("value_right", "mean"),
      **{size: (size, "mean") for size in sizes},
    }
    table = table.merge(describe(paired, by, "diff"), on=by, how="left").merge(
      paired.groupby(by, as_index=False).agg(**sides), on=by, how="left"
    )
    table["units"] = table["units"].fillna(0).astype(int)
  table["missing"] -= table["units"]
  partial = table["missing"] > 0
  table.loc[partial, shown] = math.nan
  by_design = (table["units"] == 0) & (table["not_run"] > 0)
  table["status"] = np.select(
    [partial, by_design], [INCOMPLETE, NOT_RUN], default=""
  )
  return _with_rules(table).assign(
    comparison=f"{left}-{right}", left=left, right=right
  )


def _s4a_levels(states: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
  """The three trainings' levels on the units all three hold.

  An entry that lacks a unit is withheld as in :func:`_s4a_comparison`; one
  that no unit can complete by design is left out.
  """
  group = list(_S4A_GROUP)
  by = [*group, "training", "metric"]
  names = list(_S4A_NAMES)
  complete = (units[names] == HELD).all(axis=1)
  by_design = (units[names] == NOT_RUN).any(axis=1)
  counts = (
    units[group]
    .assign(not_run=by_design, missing=~by_design & ~complete)
    .groupby(group, as_index=False)[["not_run", "missing"]]
    .sum()
  )
  levels = counts.merge(pd.DataFrame({"training": names}), how="cross").merge(
    states[["metric"]].drop_duplicates(), how="cross"
  )
  three = states.merge(
    units.loc[complete, list(_S4A_MATCH)], on=list(_S4A_MATCH), how="inner"
  )
  if three.empty:
    levels = levels.assign(units=0, mean=math.nan, se=math.nan)
  else:
    levels = levels.merge(describe(three, by), on=by, how="left")
    levels["units"] = levels["units"].fillna(0).astype(int)
  partial = levels["missing"] > 0
  levels.loc[partial, ["mean", "se"]] = math.nan
  levels["status"] = np.where(partial, INCOMPLETE, "")
  levels = levels[partial | (levels["units"] > 0)]
  columns = [*by, "units", "mean", "se", "not_run", "missing", "status"]
  levels = levels[columns].sort_values(by, ignore_index=True)
  return cast("pd.DataFrame", levels)


def _s4a_tables(
  parts: Mapping[str, Collected], suffix: str = "", fallback: str = ""
) -> dict[str, pd.DataFrame]:
  """Table S4-a, each comparison on the units both of its trainings hold.

  The vine's trainings are read as their output ``suffix`` names, the
  paper's vine, where one is given (:func:`_s4a_rows`). With a declared
  ``fallback`` vine, each vine unit reads the paper's vine or the fallback
  in all its trainings (:func:`_s4a_fallback_rows`), every table carries
  ``vine_kind``, the vines its rows read, and ``paper_vine_fallback`` lists the
  units that read the fallback.

  A unit is one an S4 run holds (:data:`_S4A_OWN`), whether or not its
  cell holds the paper's vine; S1's cells enter where they match one. A
  comparison is paired over the units both its trainings hold, and the
  levels set beside it are over those same units. The three-way levels are
  over the units all three hold, so a unit without a 5-fold run by design
  (:data:`S4A_FOLDS5_MAX_D`) is in the comparison of the other two alone.
  An entry that lacks a unit which should be there shows no result
  (:func:`_s4a_comparison`). ``table_s4a_unclipped`` repeats the joint
  comparisons without the clipped test points (:func:`_s4a_unclipped`),
  and is empty where no pair of cells holds the transforms.
  """
  if fallback:
    rows = _s4a_fallback_rows(parts, suffix, fallback)
  else:
    rows = _s4a_rows(parts, suffix)
  if rows.empty:
    return {}
  match = list(_S4A_MATCH)
  group = list(_S4A_GROUP)
  units = _s4a_units(rows, _s4a_rows(parts))
  if units.empty:
    return {}
  states = rows.merge(units, on=match, how="inner")
  ratios = _s4a_ratios(parts, states)
  metrics = rows["metric"].drop_duplicates().tolist()
  tables: list[pd.DataFrame] = []
  trimmed: list[pd.DataFrame] = []
  for left, right in S4A_COMPARISONS:
    paired = _s4a_paired(states, left, right)
    tables.append(_s4a_comparison(paired, units, metrics, left, right))
    kept = _s4a_unclipped(paired, ratios, left, right)
    trimmed.append(_s4a_comparison(kept, units, ["kl"], left, right))
  unclipped = pd.concat(trimmed, ignore_index=True).assign(
    points="unclipped", table="table_s4a"
  )
  out: dict[str, pd.DataFrame] = {
    "table_s4a": pd.concat(tables, ignore_index=True),
    "table_s4a_unclipped": unclipped if ratios else unclipped.iloc[:0],
    "table_s4a_trainings": _s4a_levels(states, units),
    "table_s4a_units": units[
      ~(units[list(_S4A_NAMES)] == HELD).all(axis=1)
    ].reset_index(drop=True),
  }
  if not fallback:
    return out
  kinds = (
    rows.groupby(group, dropna=False)["vine_kind"]
    .agg(lambda v: ",".join(sorted({str(k) for k in v.dropna()})))
    .reset_index()
  )
  per_unit = (
    rows.groupby(match, dropna=False)["vine_kind"]
    .agg(lambda v: ",".join(sorted({str(k) for k in v.dropna()})))
    .reset_index()
  )
  for name, table in list(out.items()):
    unit = name == "table_s4a_units"
    out[name] = table.merge(
      per_unit if unit else kinds, on=match if unit else group, how="left"
    )
  out["paper_vine_fallback"] = s4a_fallback_units(rows, fallback[1:])
  return out


#: The parts of S4's inputs: S1's cells, and the four reruns of them.
S4_PARTS: tuple[str, ...] = ("s1", "k", "svine", "pit", "pit5")
#: S4's own runs, whose vines ``table_s4_vines`` sets side by side; S1's
#: are in S1's summary (``table_s1_vines``).
S4_RUNS: tuple[str, ...] = S4_PARTS[1:]


def _restrict(collected: Collected, keys: Collection[str]) -> Collected:
  """The cells of ``collected`` whose keys are in ``keys``."""
  wanted = set(keys)
  tables = {
    name: frame[frame["cell"].isin(wanted)].reset_index(drop=True)
    if "cell" in frame.columns
    else frame
    for name, frame in collected.tables.items()
  }
  sources = collected.sources[collected.sources["cell"].isin(wanted)]
  superseded = collected.superseded
  if not superseded.empty:
    superseded = superseded[superseded["cell"].isin(wanted)]
    superseded = superseded.reset_index(drop=True)
  return replace(
    collected,
    tables=tables,
    sources=sources.reset_index(drop=True),
    superseded=superseded,
  )


def _member_agreement(s1: Collected, rerun: Collected) -> pd.DataFrame:
  """Each rerun cell's members against the copy of S1's cell collect read.

  A key may be finished in more than one of S1's directories, one copy
  superseded by a rerun; each pair of directories is compared on the cells
  read from both, so a superseded copy never enters. Each arm reads as S1's
  collection reads it, its adopted training as its decomposition.
  """
  label = s1.labels()[0] if not s1.sources.empty else None
  kept = s1.sources.merge(rerun.sources, on="cell", suffixes=("_s1", "_k"))
  pairs = kept[["source_s1", "source_k"]].drop_duplicates()
  frames: list[pd.DataFrame] = []
  for base, other in pairs.itertuples(index=False):
    cells = kept.loc[
      (kept["source_s1"] == base) & (kept["source_k"] == other), "cell"
    ]
    agreement = member_agreement(
      Path(str(base)), Path(str(other)), base_fmt=s1.fmt, other_fmt=rerun.fmt
    )
    if agreement.empty:
      continue
    mine = cast("pd.DataFrame", agreement[agreement["cell"].isin(cells)])
    frames.append(s1.select(mine, part=label))
  if not frames:
    return pd.DataFrame()
  return pd.concat(frames, ignore_index=True)


def _top(scores: pd.DataFrame) -> pd.DataFrame:
  """Every mixture size of every arm on the full test design, named."""
  if scores.empty:
    return scores
  top = scores[
    scores["n_test"] == scores.groupby("cell")["n_test"].transform("max")
  ].copy()
  top["arm"] = _arm(top)
  return cast("pd.DataFrame", top)


def s4_vine(collected: Collected, paper_vine: str = PAPER_VINE) -> str:
  """The vine S4's tables read: the paper's where the cells hold it.

  Parameters
  ----------
  collected : Collected
      S4's parts.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  str
      ``paper_vine`` where some score read is the paper's vine, asked for
      by its labels (``--arm vine-onedir``, ``--arm vine-folds10-onedir``,
      ...); otherwise ``averaged``, the vine itself, as before the runs
      held any other.
  """
  scores = collected.tables.get("scores", pd.DataFrame())
  if not scores.empty and _paper(scores["decomposition"], paper_vine).any():
    return paper_suffix(paper_vine)[1:]
  return "averaged"


def _as_decomposition(
  scores: pd.DataFrame, kind: str, decomposition: str
) -> pd.DataFrame:
  """The rows of vine kind ``kind``, under the label ``decomposition``."""
  if scores.empty:
    return scores
  rows = scores[scores["vine_kind"] == kind]
  return cast("pd.DataFrame", rows.assign(decomposition=decomposition))


def s4_tables(
  collected: Collected,
  *,
  partial_s1: bool = False,
  paper_vine: str = PAPER_VINE,
  fallback: Mapping[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
  """S4, the ablations: Tables S4-a and S4-c, Figure S4-b, from S1's cells.

  Where the cells hold the paper's vine (:func:`s4_vine`), every vine of
  Tables S4-a and S4-c and Figure S4-b is read as it: S1's
  ``vine-folds10-onedir`` (``-orders`` for the order mixture), the
  ``K = 10`` slice's and the simplified run's outputs of their adopted
  arms, and the in-sample and 5-fold runs' ``vine-onedir``, as the pass
  that adds them writes them (``--added``). Otherwise each reads the
  averaged vine, with a warning.

  S4's runs rerun S1's cells under S1's keys and seeds, so each comes as
  its own part (:data:`S4_PARTS`): ``s1`` for S1's output directories (an
  unlabeled input counts as ``s1``), ``k`` for the ``K = 10`` slice,
  ``svine`` for the simplified vine, ``pit`` for the in-sample transforms
  and ``pit5`` for the vine fitted on 5 folds throughout. Each is paired
  with S1's cells of the same replicate. Table S4-a reads S1's
  ``vine-folds10``, an arm of another training, so the collection must ask
  for it (``--arm vine-folds10``).

  Every replicate of an S4 part is paired with S1's cell of the same
  replicate, so S1 must hold each of them (:func:`s4_replicates`). Where
  it lacks some, as while S1's cells are still being computed, the
  summary is refused unless ``partial_s1`` is set; then each table pairs
  the replicates both hold and ``s4_reps`` names them, per part and
  backend. Never would a backend's entries silently rest on fewer
  replicates than the part ran.

  Parameters
  ----------
  collected : Collected
      The parts' cells.
  partial_s1 : bool, default=False
      Whether to summarize the pairs there are when S1 lacks some of the
      parts' replicates, instead of refusing.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.
  fallback : mapping of str to str, or None, default=None
      A declared fallback per table of :data:`FALLBACK_TABLES`, such as
      ``{"s4a": "onedir"}``: Table S4-a reads, for each unit, the paper's
      vine where it holds it in every training and the fallback vine
      otherwise, never one beside the other. ``None`` falls back nowhere,
      and every other table never does.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``s4_reps``: see :func:`s4_replicates`. With a ``fallback``:
      ``vine_kind`` in each S4-a table, and ``paper_vine_fallback``, the units
      that read the fallback vine (:func:`s4a_fallback_units`).
      ``table_s4_recal``: the recalibrated independence copula in S1's
      cells that hold it, see :func:`_s4_recal`.
      ``table_s4a``: three trainings at ``k = 1`` of the vine and of the
      chain (:data:`S4A_TRAININGS`; "10 folds" for the h-functions alone,
      the margins at 5, which for the chain is S1's own; "5 folds" for
      both; in-sample, 1 for both), each less another
      (:data:`S4A_COMPARISONS`), paired over the units both hold, with both
      levels (``left_mean``, ``right_mean``) on those units, by
      decomposition, DGP, ``d``, ``n``, backend and ``comparison``, with
      ``beyond_2se`` and ``clear`` (:func:`_with_rules`); ``not_run`` and
      ``missing`` count the group's units the comparison lacks by design
      and otherwise. ``status`` reads ``not run`` where it has none by
      design, and ``incomplete`` where any is missing, whose means and
      errors are then blank. ``table_s4a_unclipped``: its comparisons of
      the joint divergence without the test points either cell of a pair
      clipped, ``n_kept`` of ``n_test`` points on average, under ``table``.
      ``table_s4a_trainings``: the three levels on the units all three
      hold, blank where one is missing. ``table_s4a_units``: every unit
      some training lacks, its state in each (``held``, ``missing``, ``not
      run``).
      ``table_s4a_pit_sd``: the spread of each margin's training transforms
      by ``pit_folds`` (uniform: 0.289). ``figure_s4b``: each mixture's
      divergence against its size ``k``, every ``k`` from the ``K = 10``
      slice where it is read, so no step of the curve changes the card a
      member was fitted on; from S1's stored members up to ``k = 5``
      otherwise. ``s4b_agreement``:
      :func:`~npcc.experiments.study.compare.member_agreement` of the
      slice's members against S1's. ``table_s4c``: the vine less the
      simplified vine (non-simplified less simplified), paired, raw and as
      ``table_s4c_mass_corrected`` and ``table_s4c_mass_cv_corrected``;
      ``mass`` of the simplified vines. ``table_s4_vines``: per part, the
      averaged vine (the simplified vine in the simplified run), both vine
      densities and the chain side by side (:func:`vine_versions`).
  """
  labels = collected.labels()
  s1 = collected.part("s1" if "s1" in labels else "")
  parts = {label: collected.part(label) for label in labels}
  reps = s4_replicates(collected)
  lacking = reps[reps["s1_lacking_units"] > 0] if not reps.empty else reps
  if not lacking.empty and not partial_s1:
    listed = "; ".join(
      f"{row['part']}: {row['backend']} {row['dgp']} d = {row['d']} "
      f"n = {row['n']} reps {row['s1_lacking']}"
      for row in lacking.to_dict(orient="records")
    )
    raise ValueError(
      "S4 must pair every replicate of its parts with S1's cell of the same "
      f"replicate; S1 lacks {int(lacking['s1_lacking_units'].sum())}: "
      f"{listed}. Summarize once S1 holds them, or pass --allow-partial-s1 "
      "to pair the replicates both hold, named in s4_reps.csv and the "
      "manifest"
    )
  if not lacking.empty:
    logger.warning(
      "S4: S1 lacks %d replicates the parts ran; each table pairs the "
      "replicates both hold, listed in s4_reps.csv",
      int(lacking["s1_lacking_units"].sum()),
    )
  vine = s4_vine(collected, paper_vine)
  if vine == "averaged":
    logger.warning(
      "S4: no cell holds the paper's vine (labels ending in %s, asked for "
      "with --arm and read from the pass's roots with --added); Tables "
      "S4-a and S4-c and Figure S4-b read the averaged vine",
      paper_suffix(paper_vine),
    )
  suffix = "" if vine == "averaged" else paper_suffix(paper_vine)
  s1_scores = _top(s1.tables.get("scores", pd.DataFrame()))
  out: dict[str, pd.DataFrame] = {}
  if not reps.empty:
    out["s4_reps"] = reps
  recal = _s4_recal(s1)
  if not recal.empty:
    out["table_s4_recal"] = recal

  declared = dict(fallback or {})
  unknown = sorted(set(declared) - set(FALLBACK_TABLES))
  if unknown:
    raise ValueError(
      f"fallback must name tables among {list(FALLBACK_TABLES)}; got {unknown}"
    )
  vine_fallback = ""
  if "s4a" in declared:
    vine_fallback = paper_suffix(declared["s4a"])
    if declared["s4a"] == paper_vine:
      raise ValueError(
        "fallback must name another vine than the paper's; got "
        f"s4a={declared['s4a']} with --paper-vine {paper_vine}"
      )
    if not suffix:
      raise ValueError(
        "fallback must come with the paper's vine read; no cell holds "
        f"{paper_suffix(paper_vine)}. Ask for it with --arm"
      )
  out.update(_s4a_tables({**parts, "s1": s1}, suffix, vine_fallback))
  if "pit" in parts:
    pit = parts["pit"]
    pits = pd.concat(
      [
        pit.tables.get("pits", pd.DataFrame()),
        s1.tables.get("pits", pd.DataFrame()),
      ],
      ignore_index=True,
    )
    if not pits.empty:
      within = pit.tables["cells"][
        ["dgp", "d", "n", "backend"]
      ].drop_duplicates()
      pits = pits.merge(within, on=["dgp", "d", "n", "backend"], how="inner")
      out["table_s4a_pit_sd"] = describe(
        pits, ("dgp", "d", "n", "backend", "pit_folds", "variable"), "sd"
      )

  # The paper's vine is asked for by label, and is the curve's vine.
  left_out = [a for a in collected.arms if not (suffix and a.endswith(suffix))]
  if suffix:
    s1_scores = _s4b_rows(s1_scores, s1, collected.arms, vine)
  curve = (
    s1_scores[
      (s1_scores["decomposition"] != INDEPENDENCE)
      & ~s1_scores["decomposition"].isin(left_out)
      & (s1_scores["k"] <= 5)
    ]
    if not s1_scores.empty
    else s1_scores
  )
  if "k" in parts:
    slice_scores = _top(parts["k"].tables.get("scores", pd.DataFrame()))
    if suffix:
      slice_scores = _s4b_rows(slice_scores, parts["k"], collected.arms, vine)
    curve = slice_scores[
      (slice_scores["decomposition"] != INDEPENDENCE)
      & ~slice_scores["decomposition"].isin(left_out)
    ]
    agreement = _member_agreement(s1, parts["k"])
    if not agreement.empty:
      out["s4b_agreement"] = agreement
  if not curve.empty:
    out["figure_s4b"] = _with_bounds(
      describe(curve, ("dgp", "d", "n", "backend", "arm", "k", "metric"))
    )

  if "svine" in parts:
    svine = parts["svine"]
    keys = set(svine.sources["cell"])
    paired_s1 = _restrict(s1, keys)
    simple = full_scores(svine.tables.get("scores", pd.DataFrame()))
    full = full_scores(paired_s1.tables.get("scores", pd.DataFrame()))
    if suffix:
      simple = _with_vine_kind(simple, svine, decomposition="svine")
      full = _with_vine_kind(full, paired_s1)
    by = ("dgp", "d", "n", "backend", "metric")
    raw = _vine_less_svine(_s4c_pair(simple, full, suffix and vine), by)
    out["table_s4c"] = raw
    s_mass = mass_tables(svine, simple)
    v_mass = mass_tables(paired_s1, full)
    if s_mass and v_mass:
      out["mass"] = s_mass["mass"]
      for name, table in (
        ("corrected", "table_s4c_mass_corrected"),
        ("corrected_cv", "table_s4c_mass_cv_corrected"),
      ):
        both = _s4c_pair(s_mass[name], v_mass[name], suffix and vine)
        out[table] = _reported(_vine_less_svine(both, by), raw, by)
  runs = {label: part for label, part in parts.items() if label in S4_RUNS}
  out["table_s4_vines"] = _parts_vines(runs, paper_vine)
  return out


def _s4b_rows(
  scores: pd.DataFrame, part: Collected, asked: Collection[str], vine: str
) -> pd.DataFrame:
  """Figure S4-b's rows of one part with the paper's vine as the vine.

  The averaged vine and every arm asked for by label but the paper's vine
  (:func:`_with_vine_kind`, kind ``vine``) are left out, so the curve's
  vine is the paper's under its own label.
  """
  if scores.empty:
    return scores
  kinds = _with_vine_kind(scores, part)
  drop = (kinds["vine_kind"] == "averaged") | (
    kinds["decomposition"].isin(list(asked)) & (kinds["vine_kind"] != vine)
  )
  return cast("pd.DataFrame", kinds[~drop].drop(columns="vine_kind"))


def _s4c_pair(
  simple: pd.DataFrame, full: pd.DataFrame, vine: str
) -> pd.DataFrame:
  """Table S4-c's two sides, each the paper's vine where ``vine`` names it.

  Without ``vine``, the simplified run's and S1's rows as they are, read
  by their ``svine`` and ``vine`` labels; with it, each part's rows of
  that vine kind (:func:`_with_vine_kind`) under those labels.
  """
  if not vine:
    return pd.concat([simple, full], ignore_index=True)
  return pd.concat(
    [
      _as_decomposition(simple, vine, "svine"),
      _as_decomposition(full, vine, "vine"),
    ],
    ignore_index=True,
  )


def _parts_vines(
  parts: Mapping[str, Collected], paper_vine: str
) -> pd.DataFrame:
  """:func:`vine_versions` of each part's cells, ``part`` naming it.

  A part whose only adoptable decomposition is the simplified vine reads
  that as its averaged vine.
  """
  frames = []
  for label, part in parts.items():
    scores = full_scores(part.tables.get("scores", pd.DataFrame()))
    if scores.empty:
      continue
    held = set(scores["decomposition"].astype(str))
    decomposition = (
      "svine" if "svine" in held and "vine" not in held else "vine"
    )
    scores = _with_vine_kind(scores, part, decomposition=decomposition)
    table = vine_versions(
      scores.assign(part=label),
      mass_tables(part, scores),
      ("part", "backend", "d", "metric"),
      paper_vine,
    )
    frames.append(table)
  if not frames:
    return pd.DataFrame()
  return pd.concat(frames, ignore_index=True)


#: What pairs an S4 part's cell with S1's: one replicate of one DGP, ``d``,
#: ``n`` and margin backend; the part's own ``pit_folds`` may differ.
_S4_PAIRING: tuple[str, ...] = ("setting", "dgp", "d", "n", "backend", "rep")


def _rep_ranges(reps: Collection[int]) -> str:
  """Replicates as runs, such as ``0-4,7``; empty for none."""
  ordered = sorted({int(r) for r in reps})
  runs: list[str] = []
  start = previous = None
  for rep in [*ordered, None]:
    if rep is not None and previous is not None and rep == previous + 1:
      previous = rep
      continue
    if start is not None:
      runs.append(f"{start}" if start == previous else f"{start}-{previous}")
    start = previous = rep
  return ",".join(runs)


def s4_replicates(collected: Collected) -> pd.DataFrame:
  """Which replicates each S4 part ran, and which of them S1 lacks.

  Parameters
  ----------
  collected : Collected
      The parts' cells, S1's among them (the ``s1`` part, or unlabeled).

  Returns
  -------
  pandas.DataFrame
      One row per part other than S1's and per DGP, ``d``, ``n`` and
      backend: ``reps`` and ``units``, the replicates of the part's
      finished cells, and ``s1_lacking`` and ``s1_lacking_units``, those
      of them S1 holds no finished cell of (or refused for want of an
      adopted training), as runs such as ``0-4``. Empty with no part but
      S1's.
  """
  labels = collected.labels()
  base = "s1" if "s1" in labels else ""
  columns = [
    "part",
    "dgp",
    "d",
    "n",
    "backend",
    "reps",
    "units",
    "s1_lacking",
    "s1_lacking_units",
  ]
  s1_cells = collected.part(base).tables.get("cells", pd.DataFrame())
  rows: list[dict[str, object]] = []
  for label in labels:
    if label in (base, "s1", ""):
      continue
    cells = collected.part(label).tables.get("cells", pd.DataFrame())
    if cells.empty:
      continue
    key = _present(cells, _S4_PAIRING)
    held = (
      s1_cells[_present(s1_cells, key)].drop_duplicates()
      if not s1_cells.empty
      else pd.DataFrame(columns=key)
    )
    mine = cells[key].drop_duplicates()
    paired = mine.merge(held.assign(_held=True), on=key, how="left")
    paired["_held"] = paired["_held"].eq(True)
    group = [k for k in key if k not in ("setting", "rep")]
    for values, frame in paired.groupby(group, sort=True):
      axes = dict(zip(group, cast("tuple[object, ...]", values), strict=True))
      missing = frame.loc[~frame["_held"], "rep"]
      rows.append(
        {
          "part": label,
          **axes,
          "reps": _rep_ranges(frame["rep"]),
          "units": len(frame),
          "s1_lacking": _rep_ranges(missing),
          "s1_lacking_units": len(missing),
        }
      )
  return pd.DataFrame(rows, columns=columns)


#: S4-d's DGP label, and the label of S1's DGP each of its cells pairs with.
S4D_DGPS: Mapping[str, str] = MappingProxyType({"cvine": "vine"})

#: What pairs an S4-d cell with S1's: one replicate of one ``d``, ``n`` and
#: margin backend, S1's DGP read through :data:`S4D_DGPS`.
_S4D_UNIT: tuple[str, ...] = ("setting", "d", "n", "backend", "rep")

#: The seeds an S4-d cell must share with its S1 cell: everything but the
#: torch seed, which hashes the cell's own key.
_S4D_SEEDS: tuple[str, ...] = ("truth_seed", "train_seed", "test_seed")


def _s4d_order(arm: str, paper_vine: str = PAPER_VINE) -> tuple[int, str]:
  """Where an arm sits in S4-d's comparisons: the conditional ones first.

  The chain, the paper's vine, the other vine density, the averaged vine,
  independence, then every other arm by name.
  """
  if arm == "chain":
    return (0, arm)
  if arm.endswith(paper_suffix(paper_vine)):
    return (1, arm)
  if arm.endswith(tuple(paper_suffix(v) for v in PAPER_VINES)):
    return (2, arm)
  if arm.partition("-")[0] in ADOPTABLE:
    return (3, arm)
  if arm == INDEPENDENCE:
    return (4, arm)
  return (5, arm)


def _s4d_parts(collected: Collected) -> tuple[Collected, Collected]:
  """S1's part and S4-d's."""
  labels = collected.labels()
  if "s4d" not in labels:
    raise ValueError(
      f"S4-d must read its own cells under the label s4d; got the parts "
      f"{labels}: pass --in s4d=DIR beside S1's --in s1=DIR"
    )
  s1 = collected.part("s1" if "s1" in labels else "")
  return s1, collected.part("s4d")


def _s4d_cells(s1: Collected, s4d: Collected) -> pd.DataFrame:
  """Each S4-d cell beside its S1 cell, matched on :data:`_S4D_UNIT`."""
  mine = s4d.tables.get("cells", pd.DataFrame())
  theirs = s1.tables.get("cells", pd.DataFrame())
  if mine.empty:
    return pd.DataFrame()
  mine = mine.assign(s1_dgp=mine["dgp"].map(S4D_DGPS))
  unknown = sorted(set(mine.loc[mine["s1_dgp"].isna(), "dgp"]))
  if unknown:
    raise ValueError(
      f"S4-d's cells must be of a DGP in {dict(S4D_DGPS)}; got {unknown}"
    )
  seeds = [c for c in _S4D_SEEDS if c in mine.columns and c in theirs.columns]
  key = list(_S4D_UNIT)
  left = mine[[*key, "dgp", "s1_dgp", "cell", *seeds]]
  if theirs.empty:
    right = pd.DataFrame(columns=[*key, "s1_dgp", "s1_cell", *seeds])
  else:
    right = theirs[[*key, "dgp", "cell", *seeds]].rename(
      columns={"dgp": "s1_dgp", "cell": "s1_cell"}
    )
  paired = left.merge(
    right, on=[*key, "s1_dgp"], how="left", suffixes=("", "_s1")
  )
  paired["held"] = paired["s1_cell"].notna()
  agree = pd.Series(True, index=paired.index)
  for column in seeds:
    agree &= paired[column] == paired[f"{column}_s1"]
  # Unknown where S1 lacks the cell or either side records no seed.
  known = paired["held"] & bool(seeds)
  paired["seeds_agree"] = agree.astype(object).where(known, None)
  return cast("pd.DataFrame", paired)


def s4d_replicates(cells: pd.DataFrame) -> pd.DataFrame:
  """Which replicates S4-d ran, which S1 lacks, and whose seeds differ.

  Parameters
  ----------
  cells : pandas.DataFrame
      Each S4-d cell beside its S1 cell, with ``held`` and ``seeds_agree``.

  Returns
  -------
  pandas.DataFrame
      One row per DGP, ``d``, ``n`` and backend: ``reps`` and ``units``,
      S4-d's finished replicates; ``s1_lacking`` and ``s1_lacking_units``,
      those S1 holds no finished cell of; ``seeds_differ``, those whose
      truth, training or test seed is not S1's, as runs such as ``0-4``.
  """
  columns = [
    "dgp",
    "s1_dgp",
    "d",
    "n",
    "backend",
    "reps",
    "units",
    "s1_lacking",
    "s1_lacking_units",
    "seeds_differ",
  ]
  if cells.empty:
    return pd.DataFrame(columns=columns)
  rows: list[dict[str, object]] = []
  group = ["dgp", "s1_dgp", "d", "n", "backend"]
  for values, frame in cells.groupby(group, sort=True):
    axes = dict(zip(group, cast("tuple[object, ...]", values), strict=True))
    lacking = frame.loc[~frame["held"], "rep"]
    differ = frame.loc[frame["seeds_agree"].eq(False), "rep"]
    rows.append(
      {
        **axes,
        "reps": _rep_ranges(frame["rep"]),
        "units": len(frame),
        "s1_lacking": _rep_ranges(lacking),
        "s1_lacking_units": len(lacking),
        "seeds_differ": _rep_ranges(differ),
      }
    )
  return pd.DataFrame(rows, columns=columns)


def s4d_tables(
  collected: Collected,
  *,
  partial_s1: bool = False,
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """S4-d, constant dependence, each replicate paired with S1's.

  S4-d's truth is S1's simplified vine with every pair copula's shape set
  to the constant one, drawn from S1's seeds, so replicate ``r`` shares
  S1's structure, families, rotations, margins, covariates and test
  uniforms. Its cells come as the part ``s4d`` and S1's as ``s1`` (or
  unlabeled); each S4-d cell pairs with S1's cell of the DGP
  :data:`S4D_DGPS` names, at its ``d``, ``n``, backend and replicate. A
  cell whose seeds are not its S1 cell's is refused: it would pair two
  unrelated truths.

  Every comparison is ``B - A`` for two arms both parts hold, ``A`` before
  ``B`` in the order chain, the paper's vine (the one-direction vine unless
  ``paper_vine`` names the order mixture), the other vine density, the
  averaged vine, independence, then every other arm by name, such as the
  constant copulas: a positive value says that ``A`` is the closer to the
  truth. It is computed within
  a replicate in each part, and its difference across the parts,
  ``s1 - s4d``, is paired by replicate: what the comparison gains where the
  dependence moves with the covariates over where it does not.

  Parameters
  ----------
  collected : Collected
      S1's cells and S4-d's.
  partial_s1 : bool, default=False
      Whether to pair the replicates both hold when S1 lacks some of
      S4-d's, instead of refusing.
  paper_vine : str, default=PAPER_VINE
      The paper's vine, one of :data:`PAPER_VINES`.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``s4d_reps``: see :func:`s4d_replicates`. ``table_s4d_arms``: each
      arm's divergence in each ``part`` on the units both parts hold, by
      ``d``, ``n``, backend, metric and arm. ``table_s4d``: by ``d``,
      ``n``, backend, metric and ``comparison``, the ``quantity`` ``s4d``,
      ``s1`` and ``s1 - s4d``, each with ``units``, ``mean`` and ``se``,
      ``beyond_2se``, whether the mean is more than two of its standard
      errors from zero, and ``clear``, whether its 95% t interval on
      ``units - 1`` degrees of freedom leaves zero out.
      ``table_s4d_unclipped``: ``table_s4d`` again without each cell's
      clipped test points, the same for every arm of a cell
      (:func:`unclipped_scores`), its rows under ``table``;
      ``s4d_clip_share``: the share of those points per ``study``
      (``s4d``, ``s1``), ``d`` and backend (:func:`clip_share`), over the
      cells paired. ``table_s4d_vines``: per part, over the cells paired,
      the averaged vine, both vine densities and the chain side by side
      (:func:`vine_versions`).
  """
  s1, s4d = _s4d_parts(collected)
  cells = _s4d_cells(s1, s4d)
  out: dict[str, pd.DataFrame] = {"s4d_reps": s4d_replicates(cells)}
  if cells.empty:
    return out
  differ = cells[cells["seeds_agree"].eq(False)]
  if not differ.empty:
    raise ValueError(
      "S4-d's cells must draw with their S1 cell's seeds; "
      f"{len(differ)} do not: {sorted(differ['cell'])}. Run S4-d from "
      "configs/study_s4d.toml with S1's base seed"
    )
  lacking = cells[~cells["held"]]
  if not lacking.empty and not partial_s1:
    raise ValueError(
      "S4-d must pair every replicate with S1's cell of the same replicate; "
      f"S1 lacks {len(lacking)}: {sorted(lacking['cell'])}. Summarize once "
      "S1 holds them, or pass --allow-partial-s1 to pair the replicates "
      "both hold, named in s4d_reps.csv"
    )
  if not lacking.empty:
    logger.warning(
      "S4-d: S1 lacks %d replicates; each table pairs those both hold",
      len(lacking),
    )
  held = cells[cells["held"]]
  mine = full_scores(s4d.tables.get("scores", pd.DataFrame()))
  theirs = full_scores(s1.tables.get("scores", pd.DataFrame()))
  if mine.empty or theirs.empty or held.empty:
    return out
  _warn_unheld("S4-d", mine, paper_vine)
  missing = paper_vine_missing("S4-d", mine, paper_vine)
  if not missing.empty:
    out["paper_vine_missing"] = missing
  out.update(_s4d_comparisons(mine, theirs, held, paper_vine))
  if "table_s4d" not in out:
    return out
  s1_held = _restrict(s1, set(held["s1_cell"]))
  s4d_held = _restrict(s4d, set(held["cell"]))
  out["table_s4d_vines"] = _parts_vines(
    {"s4d": s4d_held, "s1": s1_held}, paper_vine
  )
  out["s4d_clip_share"] = pd.concat(
    [clip_share(s4d_held, "s4d"), clip_share(s1_held, "s1")],
    ignore_index=True,
  )
  trimmed = _s4d_comparisons(
    unclipped_scores(s4d_held, mine),
    unclipped_scores(s1_held, theirs),
    held,
    paper_vine,
  )
  out["table_s4d_unclipped"] = (
    trimmed["table_s4d"].assign(table="table_s4d")
    if "table_s4d" in trimmed
    else pd.DataFrame(columns=["table"])
  )
  return out


def _s4d_comparisons(
  mine: pd.DataFrame,
  theirs: pd.DataFrame,
  held: pd.DataFrame,
  paper_vine: str = PAPER_VINE,
) -> dict[str, pd.DataFrame]:
  """S4-d's arms and comparisons from each part's scores (:func:`s4d_tables`).

  ``mine`` and ``theirs`` are S4-d's and S1's scores, ``held`` the S4-d
  cells beside the S1 cell they pair with; empty where the parts share no
  arm on a unit.
  """
  out: dict[str, pd.DataFrame] = {}
  unit = ["d", "n", "backend", "rep", "metric"]
  frames = []
  for part, scores, cell in (("s4d", mine, "cell"), ("s1", theirs, "s1_cell")):
    if scores.empty:
      return out
    keep = scores[scores["cell"].isin(set(held[cell]))]
    frames.append(keep[[*unit, "arm", "value"]].assign(part=part))
  long = pd.concat(frames, ignore_index=True)
  wide = long.pivot_table(
    index=[*unit, "arm"], columns="part", values="value", aggfunc="first"
  )
  if not {"s4d", "s1"} <= set(wide.columns):
    return out
  both = wide.dropna().reset_index()
  if both.empty:
    return out
  levels = both.melt(
    id_vars=[*unit, "arm"], value_vars=["s4d", "s1"], var_name="part"
  )
  out["table_s4d_arms"] = describe(
    levels, ("d", "n", "backend", "metric", "part", "arm")
  )
  arms = sorted(set(both["arm"]), key=lambda a: _s4d_order(a, paper_vine))
  per_part = {
    part: both.pivot_table(
      index=unit, columns="arm", values=part, aggfunc="first"
    )
    for part in ("s4d", "s1")
  }
  rows = []
  for i, first in enumerate(arms):
    for second in arms[i + 1 :]:
      gain = {
        part: frame[second] - frame[first] for part, frame in per_part.items()
      }
      gain["s1 - s4d"] = gain["s1"] - gain["s4d"]
      for quantity, values in gain.items():
        rows.append(
          values.dropna()
          .rename("value")
          .reset_index()
          .assign(comparison=f"{second} - {first}", quantity=quantity)
        )
  if not rows:
    return out
  table = describe(
    pd.concat(rows, ignore_index=True),
    ("d", "n", "backend", "metric", "comparison", "quantity"),
  )
  out["table_s4d"] = _with_rules(table)
  return out


#: The quantities of S4's recal table: the arm, then each paired difference
#: as ``(name, minuend, subtrahend)``.
_S4_RECAL_PAIRS: tuple[tuple[str, str, str], ...] = (
  ("recal - independence", "recal", INDEPENDENCE),
  ("chain - recal", "chain", "recal"),
  ("vine - recal", "vine", "recal"),
)


def _s4_recal(s1: Collected) -> pd.DataFrame:
  """The recalibrated independence copula in S1's cells, paired by replicate.

  Its divergence and, paired within a replicate, ``recal - independence``,
  ``chain - recal`` and ``vine - recal`` (the vine read as the study's, so
  the adopted ``vine-folds10`` where the summary adopts it), as
  ``quantity``, by DGP, ``d``, ``n``, backend and metric. ``vine`` names
  that vine by its own label in the rows of ``vine - recal``, the only ones
  that read it, and is blank in the others. A group enters
  where every one of its cells holds recal, so that recal's entries rest on
  the replicates the other arms' do; a group where only some do is left
  out, with a warning.
  """
  scores = full_scores(s1.tables.get("scores", pd.DataFrame()))
  if scores.empty or not scores["arm"].eq("recal").any():
    return pd.DataFrame()
  group = _present(scores, ("dgp", "d", "n", "backend", "pit_folds"))
  cells = scores.groupby(group)["cell"].nunique()
  holding = (
    scores[scores["arm"] == "recal"]
    .groupby(group)["cell"]
    .nunique()
    .reindex(cells.index, fill_value=0)
  )
  whole = holding.eq(cells)
  for where, held in holding[~whole & holding.gt(0)].items():
    logger.warning(
      "S4: recal is left out of %s = %s; %d of its %d cells hold it",
      ", ".join(group),
      where,
      held,
      cells[where],
    )
  kept = whole[whole].index.to_frame(index=False)
  frame = scores.merge(kept, on=group)
  frame = frame[frame["arm"].isin(["recal", INDEPENDENCE, "chain", "vine"])]
  unit = _present(frame, (*_UNIT, "backend", "pit_folds", "metric"))
  wide = frame.pivot_table(
    index=unit, columns="arm", values="value", aggfunc="first"
  )
  quantities = {"recal": wide["recal"]}
  for name, minuend, subtrahend in _S4_RECAL_PAIRS:
    if {minuend, subtrahend} <= set(wide.columns):
      quantities[name] = wide[minuend] - wide[subtrahend]
  long = pd.concat(
    [
      values.dropna().rename("value").reset_index().assign(quantity=name)
      for name, values in quantities.items()
    ],
    ignore_index=True,
  )
  table = describe(
    long, ("dgp", "d", "n", "backend", "pit_folds", "metric", "quantity")
  )
  return _with_recal_vine(table, s1, frame, group)


def _with_recal_vine(
  table: pd.DataFrame,
  collected: Collected,
  scores: pd.DataFrame,
  by: Sequence[str],
) -> pd.DataFrame:
  """``table`` with ``vine``, the vine its ``vine - recal`` rows read.

  ``vine`` is the stored vine's own label (:func:`_stored_labels`) in those
  rows, the only ones that read a vine, and blank in the others. ``scores``
  are the rows ``table`` was built from, and ``by`` its cell axes.
  """
  labels = _stored_labels(collected, scores[scores["arm"] == "vine"], by)
  table = table.merge(labels, on=list(by), how="left")
  reads = table["quantity"] == "vine - recal"
  return table.assign(vine=table["vine"].where(reads, ""))


def _stored_labels(
  collected: Collected, vines: pd.DataFrame, by: Sequence[str]
) -> pd.DataFrame:
  """The label under which the cells hold the vine read as the study's.

  ``vines`` are the rows read as ``vine``: the training adopted at their
  ``d`` and part, such as ``vine-folds10``, or the study's own.
  """
  adopted = collected.expected_labels()
  parts = (
    vines["part"].astype(str)
    if "part" in vines.columns
    else pd.Series("", index=vines.index)
  )
  read = [
    adopted.get((part, cell), {}).get("vine", "vine")
    for part, cell in zip(parts, vines["cell"].astype(str), strict=True)
  ]
  named = vines.assign(vine=read).groupby(list(by), dropna=False)["vine"]
  joined = named.agg(lambda v: ",".join(sorted(set(v))))
  return cast("pd.DataFrame", joined.reset_index())


def _vine_less_svine(scores: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
  """Table S4-c: the vine's divergence less the simplified vine's."""
  if scores.empty:
    return pd.DataFrame()
  pair = scores[scores["decomposition"].isin(["vine", "svine"])]
  versus = against(
    pair,
    {"decomposition": "svine"},
    _pairing("backend", "pit_folds", "copula_backend"),
  )
  return describe(versus[versus["decomposition"] == "vine"], by, "diff")


#: The timing steps of a copula fit and of its test evaluation. The paper
#: reports one evaluation of the test points, the one at the fitted
#: transforms; ``copula_eval_true``, at the true ones, is a diagnostic only a
#: simulation can run, and is left out.
_FIT_STEPS: tuple[str, ...] = ("structure", "copula_fit")
_EVAL_STEPS: tuple[str, ...] = ("copula_eval",)


def s5_tables(collected: Collected) -> dict[str, pd.DataFrame]:
  """S5, cost: Figure S5's input, from the timing rows.

  Parameters
  ----------
  collected : Collected
      S5's cells, all on one GPU.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``figure_s5``: per backend, decomposition, ``training``, ``d`` and
      ``n``, the wall time of fitting every member, of evaluating them on
      the test points at the fitted transforms (not again at the true
      ones), the regressions fitted and the seconds per
      regression, each the mean over units; ``margins`` rows give the
      margins' fit and evaluation. An arm of another training, labeled
      ``<decomposition>-<training>`` in the cells (S5's vine is
      ``vine-folds10``), is read as its decomposition, its training in
      ``training``, so a chain is set beside the vine whatever trained it;
      so is the vine adopted at each ``d`` (:attr:`Collected.adopt`), such
      as 10 folds at ``d <= 10`` and 20 at ``d = 20``.
  """
  timing = collected.tables.get("timing", pd.DataFrame())
  if timing.empty:
    return {}
  timing = timing.copy()
  timing["part"] = np.select(
    [
      timing["step"].isin(_FIT_STEPS),
      timing["step"].isin(_EVAL_STEPS),
      timing["step"].eq("margin_fit"),
      timing["step"].isin(["copula_data", "margin_eval"]),
    ],
    ["fit", "eval", "fit", "eval"],
    default="other",
  )
  timing["decomposition"] = timing["decomposition"].where(
    timing["step"].isin(_FIT_STEPS + _EVAL_STEPS), "margins"
  )
  label = timing["decomposition"].astype(str).str.partition("-")
  timing["decomposition"] = label[0]
  timing["training"] = label[2]
  if collected.adopt and "d" in timing.columns:
    # An adopted vine reads as "vine" already; its training is the adopted
    # one at the cell's d.
    adopted = (label[0] == "vine") & (label[2] == "")
    trained = timing["d"].map(lambda d: collected.training_at(int(d)))
    timing["training"] = label[2].where(~adopted, trained)
  keys = [
    "cell",
    *_present(timing, ("dgp", "d", "n", "backend", "rep")),
    "device_name",
    "decomposition",
    "training",
  ]
  timing = timing[timing["part"] != "other"]
  wide = timing.pivot_table(
    index=keys, columns="part", values="seconds", aggfunc="sum", fill_value=0.0
  ).reset_index()
  regressions = cast(
    "pd.DataFrame",
    timing[timing["part"] == "fit"]
    .groupby(keys, as_index=False)["regressions"]
    .sum(min_count=1),
  )
  wide = wide.merge(regressions, on=keys, how="left")
  wide["seconds_per_regression"] = wide["fit"] / wide["regressions"]
  by = ("dgp", "d", "n", "backend", "device_name", "decomposition", "training")
  frames = [
    describe(wide, by, column).assign(quantity=column)
    for column in ("fit", "eval", "regressions", "seconds_per_regression")
    if column in wide.columns
  ]
  return {"figure_s5": pd.concat(frames, ignore_index=True)}
