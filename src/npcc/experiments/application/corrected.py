"""A1 on corrected PITs, from the arrays the finished cells stored.

``python -m npcc.experiments.application.corrected run --config CFG --run
RUN --out OUT --learner LEARNER`` refits A1's copula step on the margins'
PITs every finished cell stored (``predictions.npz``), through the copula
step S3 runs (:func:`~npcc.experiments.corrected.fit_corrected`), with the
PITs and the copula learner as inputs:

- ``--learner tabpfn-quantiles`` (a tabular learner): the PITs are
  corrected given ``Z`` out of fold on the training days, and every copula
  is fitted on the corrected PITs with S1's controls (``--s1-config``).
- ``--learner timesfm`` (the margins' own time series learner): the
  margins' own PITs, no correction, every copula a one-step forecaster with
  A1's copula controls, as the run fitted them.

No margin is fitted again. ``Z`` is drawn again from the station's data
(:meth:`~npcc.experiments.application.series.DailySeries.features`), and
the cell's stored issues and test rows must be the station's. Before any
fit, the margins' read-out is rebuilt from the stored quantiles and checked
as the constant stage checks it (:func:`~npcc.experiments.application.
constant.readout_check`).

**Arms** (the ``arm`` of every table): ``chain`` (the mixture of the ``k``
orders drawn from the base seed) and ``chain-first`` (its first order);
``vine-onedir`` and ``vine-orders`` (the vine on structures selected and
drawn on the copula's training PITs, its h-functions over ten folds, read
as the one-direction and the all-orders density), with ``-first`` for the
first structure, and ``vine-averaged``, log score only; ``constant-vine``
(on the same structures) and ``constant-gaussian``; ``independence`` (on
the copula's margins: corrected ones when corrected) and, when corrected,
``independence-uncorrected`` (on the margins' own PITs). With ``--noz``,
``chain-noz``, log score only.

**Log score** per test day: the margins' stored log densities, the
correction's, and the copula's at the corrected PITs.

**Draws** at the run's scored days, ``n_draws`` each, from the run's common
random numbers (:func:`~npcc.experiments.application.forecast.
common_uniforms`), the all-orders vine's orders from
:func:`~npcc.experiments.application.forecast.order_choices`: each arm's
copula draw ``V`` goes back through the correction's inverse given ``Z``
(:meth:`~npcc.experiments.corrected.CorrectedFit.invert_correction`, which
checks that the correction gives ``V`` back) and through the margins'
quantile function. They are scored as the run scores its arms, rescored
with the centered variogram score among the columns, and again on the
margins of the independence copula on the copula's margins (the
same-margins diagnostic, ``margins = "independence"``).

**Draw groups.** A tabular learner's predictions depend, in their last
digits, on the rows predicted with them, and an inverse Rosenblatt
transform carries that on from variable to variable. ``--draw-groups K``
draws the scored days in ``K`` groups, one after the other, each every
``K``-th scored day by the calendar. With draws on every day and ``K = 7``,
the first group makes the prediction calls of a run that draws on every
seventh day, and so gives its draws.

**Outputs**, under a new ``--out``, per cell: ``log_scores``,
``draw_scores``, ``members`` (each member's copula log density per test
day), ``corrected_pits`` (the corrected and uncorrected PITs' SD per
variable on the training and test days), ``timing``, ``check.json``,
``draws.npz`` (each sampled arm's draws, and the copula's PITs of the
observations, :func:`write_cell`) and ``DONE`` last. ``collect`` stacks them at the root and
writes the thin tables of :func:`summarize`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.core import draw_orders
from npcc.core.registry import backend_spec
from npcc.experiments._study import code_provenance, replace_text, write_table
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import (
  _readout,
  _refuse,
  _training,
  knot_levels,
)
from npcc.experiments.application.derived import derive
from npcc.experiments.application.forecast import (
  copula_controls,
  copula_data,
  member_index,
  order_choices,
)
from npcc.experiments.application.rescore import same_margins, triple_scores
from npcc.experiments.application.runner import (
  Cell,
  _possible_members,
  application_cells,
  humidity_on_test_days,
)
from npcc.experiments.application.scores import (
  CENTERED,
  DRAW_PAIRED,
  Bootstrap,
  crps_column,
  date_block_summary,
  paired_difference,
  score_draws,
)
from npcc.experiments.application.seal import check_dates, check_unsealed
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.corrected import (
  CHAIN,
  CONSTANT_GAUSSIAN,
  CONSTANT_VINE,
  INDEPENDENCE,
  NOZ_CHAIN,
  VINE_ARM,
  CopulaData,
  CorrectedFit,
  CorrectedSettings,
  fit_corrected,
  pit_spread,
  spread_summary,
  tabular_controls,
  vine_label,
)
from npcc.experiments.scores import joint_nll
from npcc.experiments.study._timing import StepTimer

if TYPE_CHECKING:
  from collections.abc import Sequence

  from npcc.core import FitControlsRosenblattBicop
  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.series import DailySeries

__all__ = [
  "UNCORRECTED",
  "A1Cell",
  "a1_cell",
  "main",
  "station_scores",
  "summarize",
  "write_cell",
]

logger = logging.getLogger(__name__)

#: The independence copula on the margins' own PITs, beside a correction.
UNCORRECTED = "independence-uncorrected"
#: The suffix of an arm's first member alone.
FIRST = "-first"
#: The tables each cell writes, beside ``check.json`` and ``draws.npz``.
TABLES = ("log_scores", "draw_scores", "members", "corrected_pits", "timing")
#: The draw scores paired with the chain's in :func:`summarize`.
DRAW_SCORES = (*DRAW_PAIRED, CENTERED)
#: The reference every arm is paired with, and the sign of every pair.
REFERENCE = CHAIN
SIGN = "arm minus reference; positive is worse than the reference"


def _arm_names(hfunc_folds: int) -> dict[str, str]:
  """Each fitted arm's name in A1's tables."""
  vine = vine_label(hfunc_folds)
  return {
    CHAIN: CHAIN,
    NOZ_CHAIN: NOZ_CHAIN,
    vine: "vine-averaged",
    f"{vine}-onedir": "vine-onedir",
    f"{vine}-orders": "vine-orders",
    CONSTANT_VINE: CONSTANT_VINE,
    CONSTANT_GAUSSIAN: CONSTANT_GAUSSIAN,
  }


@dataclass(frozen=True)
class A1Cell:
  """One cell's corrected copula step, as rows and arrays.

  Attributes
  ----------
  log_scores : pandas.DataFrame
      Per test day and arm: ``copula_logpdf`` (the correction's and the
      copula's log densities) and ``joint_nll``.
  draw_scores : pandas.DataFrame
      Per scored day, sampled arm and ``margins`` (``own``, or
      ``independence`` for the same-margins diagnostic): the run's draw
      scores and the rescored columns.
  members : pandas.DataFrame
      Per test day, arm and member: the member's copula log density.
  spread : pandas.DataFrame
      Per source, split and variable: the PITs' rows, mean and SD.
  timing : pandas.DataFrame
      Every timed step.
  checks : dict
      The read-out checks' gaps, the training rows, the structures, the
      fold check and the round trip of every sampled arm.
  copula_draws : dict of str to numpy.ndarray
      Each sampled arm's copula draws ``V``, ``(n, m, 3)``.
  pit_draws : dict of str to numpy.ndarray
      The same through the correction's inverse, the margins' PITs.
  draws : dict of str to numpy.ndarray
      The same on the variables' scales, ``(n, m, 3)``.
  fit : CorrectedFit
      The fit.
  issue : numpy.ndarray
      Every row's issue time, ``(T,)``.
  """

  log_scores: pd.DataFrame
  draw_scores: pd.DataFrame
  members: pd.DataFrame
  spread: pd.DataFrame
  timing: pd.DataFrame
  checks: dict[str, object]
  copula_draws: dict[str, np.ndarray]
  pit_draws: dict[str, np.ndarray]
  draws: dict[str, np.ndarray]
  fit: CorrectedFit
  issue: np.ndarray


def learner_controls(
  cfg: ApplicationConfig,
  cell: Cell,
  learner: str,
  device: torch.device,
  s1_config: Path | None,
) -> FitControlsRosenblattBicop:
  """The copula learner's controls: S1's for a tabular one, A1's otherwise.

  Parameters
  ----------
  cfg : ApplicationConfig
      The run's settings.
  cell : Cell
      The cell, whose ``L`` sets a forecaster's window.
  learner : str
      The copula learner's backend.
  device : torch.device
      The device.
  s1_config : pathlib.Path or None
      S1's configuration, which a tabular learner needs.

  Returns
  -------
  FitControlsRosenblattBicop
      The controls of every regression of the copula step.

  Raises
  ------
  ValueError
      If a tabular learner lacks S1's configuration.
  """
  if backend_spec(learner).requires_chronological_history:
    return copula_controls(cfg, cell.context_length, str(device))
  if s1_config is None:
    raise ValueError(
      f"s1_config must name S1's configuration for the tabular learner "
      f"{learner!r}; got none"
    )
  return tabular_controls(s1_config, learner, device)


def a1_cell(
  cfg: ApplicationConfig,
  cell: Cell,
  cell_dir: Path,
  *,
  settings: CorrectedSettings,
  device: torch.device,
  knots: np.ndarray,
  train_issue: np.ndarray | None = None,
  no_draws: Sequence[str] = (),
  draw_groups: int = 1,
) -> A1Cell:
  """The corrected copula step of one finished cell, scored as its arms.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cell was computed under.
  cell : Cell
      The cell.
  cell_dir : pathlib.Path
      Its folder, holding ``predictions.npz`` and ``draws.npz``.
  settings : CorrectedSettings
      The copula step; its ``orders``, ``structure_seed`` and ``k_max`` are
      replaced by the run's.
  device : torch.device
      The device.
  knots : numpy.ndarray
      The margins' knot levels (:func:`~npcc.experiments.application.
      constant.knot_levels`).
  train_issue : numpy.ndarray of datetime64, optional
      The training days the fits must read, such as a stored corrected
      cell's ``train_issue``; the cell is refused if its own differ.
  no_draws : sequence of str, default=()
      Arms, by their table names, that are not drawn from; their log
      scores stay.
  draw_groups : int, default=1
      The groups the scored days are drawn in, one after the other: every
      arm and its correction's inverse at the days of the first, then at
      those of the second (:func:`_grouped_days`). The first group's
      prediction calls are those of a run whose ``draw_stride`` is
      ``draw_groups`` times this one's.

  Returns
  -------
  A1Cell
      Its rows and arrays.

  Raises
  ------
  ValueError
      If the stored arrays do not match the station's series, a read-out
      check fails, the training days are not ``train_issue``, the
      correction does not give a draw back, or ``draw_groups`` is not
      positive.
  """
  if draw_groups < 1:
    raise ValueError(f"draw_groups must be at least 1; got {draw_groups}")
  start = time.perf_counter()
  read = _readout(cfg, cell, cell_dir, knots)
  _refuse(cell, read.gaps)
  series, logpdf, tests, scored = (
    read.series,
    read.logpdf,
    read.tests,
    read.scored,
  )
  d = len(MODELED)
  u = copula_data(read.pits)
  data = CopulaData(
    u=u, x=series.features(), train=series.training_rows(), test=tests
  )
  if train_issue is not None and not np.array_equal(
    series.issue[data.fitted_rows], np.asarray(train_issue, series.issue.dtype)
  ):
    raise ValueError(
      f"cell {cell.key} must fit on the given training days; got "
      f"{int(data.fitted_rows.sum())} days against {len(train_issue)}"
    )
  orders = draw_orders(d, [cfg.base_seed + j for j in range(cfg.k)])
  cell_settings = CorrectedSettings(
    controls=settings.controls,
    correct=settings.correct,
    correction_folds=settings.correction_folds,
    hfunc_folds=settings.hfunc_folds,
    orders=tuple(tuple(int(v) for v in o) for o in orders),
    structure_seed=cfg.base_seed,
    k_max=cfg.k,
    arms=settings.arms,
    criterion=settings.criterion,
  )
  timer = StepTimer(
    device,
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "backend": settings.controls.backend,
    },
  )
  fit = fit_corrected(data, cell_settings, device=device, timer=timer)
  names = _arm_names(settings.hfunc_folds)
  corrected = fit.correction is not None
  margins = logpdf[tests] + fit.correction_logs.T
  case = {
    "station": cell.station,
    "context_length": cell.context_length,
    "issue": series.issue[tests],
  }
  correction = fit.correction_logs.sum(axis=0)
  logs: dict[str, np.ndarray] = {}
  member_frames = []
  for label, arm in fit.arms.items():
    name = names[label]
    logs[name] = _log_mean_exp(arm.fitted)
    if arm.fitted.shape[0] > 1 and label != CONSTANT_GAUSSIAN:
      logs[name + FIRST] = arm.fitted[0]
    for j in range(arm.fitted.shape[0]):
      member_frames.append(
        pd.DataFrame(
          {
            **case,
            "arm": name,
            "member": j,
            "described": arm.described[j],
            "copula_logpdf": arm.fitted[j],
          }
        )
      )
  logs[INDEPENDENCE] = np.zeros(len(tests))
  rows = [
    pd.DataFrame(
      {
        **case,
        "arm": name,
        "copula_logpdf": values + correction,
        "joint_nll": joint_nll(values, margins),
      }
    )
    for name, values in logs.items()
  ]
  if corrected:
    rows.append(
      pd.DataFrame(
        {
          **case,
          "arm": UNCORRECTED,
          "copula_logpdf": 0.0,
          "joint_nll": joint_nll(np.zeros(len(tests)), logpdf[tests]),
        }
      )
    )
  log_scores = pd.concat(rows, ignore_index=True)

  choices, levels = read.choices, read.levels
  n, m, _ = levels.shape
  orders_of = order_choices(series, scored)
  vine = vine_label(settings.hfunc_folds)
  sampled: dict[str, tuple[str, int]] = {INDEPENDENCE: (INDEPENDENCE, 1)}
  for label in fit.arms:
    if label == vine or label == NOZ_CHAIN or names[label] in no_draws:
      continue
    size = fit.arms[label].fitted.shape[0]
    sampled[names[label]] = (label, size)
  copula_draws = {name: np.empty((n, m, d)) for name in sampled}
  pit_draws = {name: np.empty((n, m, d)) for name in sampled}
  trips: dict[str, list[dict[str, float]]] = {name: [] for name in sampled}
  for days in _grouped_days(series, scored, draw_groups):
    at = np.repeat(scored[days], m)
    flat = levels[days].reshape(-1, d)
    pick = choices[days].reshape(-1)
    along = orders_of[days].reshape(-1)
    for name, (label, size) in sampled.items():
      with timer.step("sample", decomposition=name):
        v = fit.sample(
          label,
          member_index(pick, size),
          flat,
          at,
          along if label.endswith("-orders") else None,
        )
      if not ((v >= 0.0) & (v <= 1.0)).all():
        raise ValueError(f"The {name} arm must draw in the unit cube")
      pits, check = fit.invert_correction(v, at)
      trips[name].append(check)
      copula_draws[name][days] = v.reshape(-1, m, d)
      pit_draws[name][days] = pits.reshape(-1, m, d)
  round_trip = {name: _round_trip(checks) for name, checks in trips.items()}
  draws = {name: read.margins.icdf(pit_draws[name]) for name in sampled}
  if corrected:
    copula_draws[UNCORRECTED] = levels
    pit_draws[UNCORRECTED] = levels
    draws[UNCORRECTED] = read.margins.icdf(levels)
  draw_scores = _draw_scores(series, cell, scored, draws)
  spread = cast("dict[str, list[dict[str, float]]]", fit.info["spread"])
  spread_rows = pd.DataFrame(
    [
      {
        "station": cell.station,
        "context_length": cell.context_length,
        "source": key.split("_")[0],
        "split": key.split("_")[1],
        **values,
      }
      for key, entries in spread.items()
      for values in entries
    ]
  )
  checks: dict[str, object] = {
    "station": cell.station,
    "context_length": cell.context_length,
    "learner": settings.controls.backend,
    "corrected": corrected,
    "test_days": len(tests),
    "scored_days": n,
    "draw_groups": draw_groups,
    "training_days_with_pseudo_obs": fit.info["train_rows"],
    "structures": fit.info["structures"],
    "folds": fit.info.get("folds"),
    "clamped_v": fit.info.get("clamped_v"),
    **read.gaps,
    "round_trip": round_trip,
    "nonfinite": {
      name: int((~np.isfinite(values)).sum()) for name, values in logs.items()
    },
    "seconds": time.perf_counter() - start,
    "device_name": timer.device_name,
  }
  return A1Cell(
    log_scores=log_scores,
    draw_scores=draw_scores,
    members=pd.concat(member_frames, ignore_index=True),
    spread=spread_rows,
    timing=pd.DataFrame(timer.rows),
    checks=checks,
    copula_draws=copula_draws,
    pit_draws=pit_draws,
    draws=draws,
    fit=fit,
    issue=series.issue,
  )


def _grouped_days(
  series: DailySeries, scored: np.ndarray, groups: int
) -> list[np.ndarray]:
  """The scored days' positions in each group that holds any, in order.

  Group ``g`` holds the ``g``-th scored day and every ``groups``-th after it,
  by the calendar as :func:`~npcc.experiments.application.forecast.
  scored_issues` counts them, so a missing day moves no other day to
  another group.
  """
  day = series.issue[scored].astype("datetime64[D]").astype(np.int64)
  group = (day - day[0]) // series.cfg.draw_stride % groups
  return [np.flatnonzero(group == g) for g in np.unique(group)]


def _round_trip(checks: Sequence[dict[str, float]]) -> dict[str, float]:
  """An arm's round trip over its groups: the largest gap, points summed."""
  gap = "round_trip_max_abs_diff"
  return {
    key: max(c[key] for c in checks)
    if key == gap
    else sum(c[key] for c in checks)
    for key in checks[0]
  }


def _log_mean_exp(member_logs: np.ndarray) -> np.ndarray:
  """The equal-weight mixture's log density from its members', ``(k, n)``."""
  top = np.max(member_logs, axis=0)
  safe = np.where(np.isfinite(top), top, 0.0)
  return safe + np.log(np.mean(np.exp(member_logs - safe), axis=0))


def _draw_scores(
  series: DailySeries,
  cell: Cell,
  scored: np.ndarray,
  draws: dict[str, np.ndarray],
) -> pd.DataFrame:
  """Every sampled arm's draw scores, on its own margins and on the reference.

  The same-margins diagnostic re-ranks each arm's draws onto the draws of
  the independence copula on the copula's margins, so that two arms differ
  there by their dependence alone.
  """
  daily = series
  observed = daily.y[scored]
  scale = np.nanstd(daily.y[daily.training_rows()], axis=0)
  mean3, scale3 = _training(daily)
  reference = draws[INDEPENDENCE]
  frames = []
  for name, measured in draws.items():
    full = np.concatenate([measured, derive(measured, MODELED, DERIVED)], -1)
    frame = score_draws(observed, full, scale)
    rescored = pd.DataFrame(triple_scores(measured, observed, mean3, scale3))
    frame = pd.concat(
      [frame, rescored.drop(columns=frame.columns, errors="ignore")], axis=1
    )
    frame.insert(0, "margins", "own")
    frame.insert(0, "arm", name)
    frames.append(frame)
    ranked = (
      measured if name == INDEPENDENCE else same_margins(measured, reference)
    )
    same = pd.DataFrame(triple_scores(ranked, observed, mean3, scale3))
    same.insert(0, "margins", INDEPENDENCE)
    same.insert(0, "arm", name)
    frames.append(same)
  out = pd.concat(frames, ignore_index=True)
  out.insert(0, "issue", np.tile(daily.issue[scored], len(frames)))
  out.insert(0, "context_length", cell.context_length)
  out.insert(0, "station", cell.station)
  return out


#: The columns of a day of one arm's score, in :func:`summarize`.
_LONG = ["station", "context_length", "issue", "arm", "score", "value"]
#: The vines every arm is also paired with, beside the chain.
_VINES = ("vine-onedir", "vine-orders")


#: The correction's worth: corrected independence less uncorrected.
CORRECTION_PAIR = (INDEPENDENCE, UNCORRECTED)
#: The chain without ``Z`` against each constant copula, on the log score.
NOZ_PAIRS = ((NOZ_CHAIN, CONSTANT_VINE), (NOZ_CHAIN, CONSTANT_GAUSSIAN))
#: The scores of the same-margins table, read off ``margins = "independence"``.
SAME_MARGIN_SCORES = (
  "energy",
  "variogram",
  CENTERED,
  *(crps_column(v) for v in DERIVED),
)
#: The CRPS of the three modeled variables from the draws.
MODELED_CRPS = tuple(crps_column(v) for v in MODELED)


def _pairs(
  arms: Sequence[str],
  references: Sequence[str],
  extra: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
  """Every arm less each reference it is not, then ``extra``."""
  out = [(a, r) for r in references if r in arms for a in arms if a != r]
  return out + [(a, r) for a, r in extra if a in arms and r in arms]


def _paired_rows(
  group: pd.DataFrame,
  length: int,
  score: str,
  pairs: Sequence[tuple[str, str]] | None = None,
  margins: str = "own",
  boot: Bootstrap | None = None,
) -> list[dict[str, object]]:
  """Each pair's difference within a case, on one score and ``L``.

  ``pairs`` defaults to every arm less the chain and less each vine
  output, the correction's pair, and the chain without ``Z`` less each
  constant copula.
  """
  wide = group.pivot_table(
    index=["station", "issue"], columns="arm", values="value"
  )
  arms = list(wide.columns)
  if pairs is None:
    pairs = _pairs(arms, (REFERENCE, *_VINES), (CORRECTION_PAIR, *NOZ_PAIRS))
  rows: list[dict[str, object]] = []
  for arm, reference in pairs:
    if arm not in wide.columns or reference not in wide.columns:
      continue
    both = wide[[arm, reference]].dropna()
    if both.empty:
      continue
    row = paired_difference(
      both,
      arm,
      reference,
      context_length=length,
      score=score,
      margins=margins,
      boot=boot,
    )
    rows.append(
      {
        "context_length": length,
        "score": score,
        "primary": arm,
        "reference": reference,
        "n_cases": row["n_cases"],
        "primary_minus_reference": row["mean"],
        "low": row["low"],
        "high": row["high"],
        "added_after_l365": True,
        "source": "corrected",
      }
    )
  return rows


def _diagnostics(
  draw_scores: pd.DataFrame, boot: Bootstrap | None = None
) -> dict[str, pd.DataFrame]:
  """The same-margins table and the modeled variables' CRPS from draws."""
  out: dict[str, pd.DataFrame] = {}
  for name, margins, scores, pairs in (
    ("a1_same_margins", INDEPENDENCE, SAME_MARGIN_SCORES, "same"),
    ("a1_crps_margins", "own", MODELED_CRPS, "crps"),
  ):
    rows: list[dict[str, object]] = []
    chosen = draw_scores[draw_scores["margins"] == margins]
    for score in (c for c in scores if c in chosen.columns):
      long = chosen.assign(score=score, value=chosen[score])[_LONG].copy()
      long["issue"] = pd.to_datetime(long["issue"]).astype("datetime64[ns]")
      for length, group in long.groupby("context_length"):
        arms = sorted(set(group["arm"]))
        wanted = (
          _pairs(
            arms,
            (INDEPENDENCE,),
            (
              *((vine, REFERENCE) for vine in _VINES),
              *(
                (arm, constant)
                for arm in (REFERENCE, "vine-orders")
                for constant in (CONSTANT_VINE, CONSTANT_GAUSSIAN)
              ),
            ),
          )
          if pairs == "same"
          else _pairs(arms, (REFERENCE, INDEPENDENCE))
        )
        found = _paired_rows(group, int(length), score, wanted, margins, boot)
        rows.extend({**r, "margins": margins} for r in found)
    out[name] = pd.DataFrame(rows)
  return out


#: The arms of :func:`station_scores`, each mixture whole.
STATION_ARMS = (
  REFERENCE,
  NOZ_CHAIN,
  *_VINES,
  CONSTANT_VINE,
  CONSTANT_GAUSSIAN,
  INDEPENDENCE,
  UNCORRECTED,
)
#: The keys of a draw score's row; the rest are scores, except the shares
#: of draws breaking a physical check (``violation_*``).
_DRAW_KEYS = ("station", "context_length", "issue", "arm", "margins")


def station_scores(
  log_scores: pd.DataFrame, draw_scores: pd.DataFrame
) -> pd.DataFrame:
  """Each station's mean score over its days, per arm, score and ``L``.

  Parameters
  ----------
  log_scores, draw_scores : pandas.DataFrame
      The collected cells' rows.

  Returns
  -------
  pandas.DataFrame
      ``score``, ``context_length``, ``station``, ``arm`` and ``value``,
      the mean over the station's days, for the arms of
      :data:`STATION_ARMS`: the log score (``joint_nll``) and every draw
      score on the arm's own margins, not the shares of draws breaking a
      physical check. An arm without draws, such as ``chain-noz``, has the
      log score alone.
  """
  logs = log_scores[log_scores["arm"].isin(STATION_ARMS)]
  long = [logs.assign(score="joint_nll", value=logs["joint_nll"])[_LONG]]
  own = draw_scores[
    (draw_scores["margins"] == "own") & draw_scores["arm"].isin(STATION_ARMS)
  ]
  for score in own.columns:
    if (
      score in _DRAW_KEYS
      or score.startswith("violation_")
      or not pd.api.types.is_numeric_dtype(own[score])
    ):
      continue
    long.append(own.assign(score=score, value=own[score])[_LONG])
  frame = pd.concat(long, ignore_index=True)
  keys = ["score", "context_length", "station", "arm"]
  return cast(
    "pd.DataFrame",
    frame.groupby(keys, as_index=False, sort=True)["value"].mean(),
  )


def summarize(
  log_scores: pd.DataFrame,
  draw_scores: pd.DataFrame,
  checks: pd.DataFrame,
  k: int,
  humidity: pd.DataFrame | None = None,
  members: pd.DataFrame | None = None,
  spread: pd.DataFrame | None = None,
  boot: Bootstrap | None = None,
  every: int | None = None,
  extra_block: int | None = None,
  first_days: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
  """The thin tables: levels, differences from the chain, and counts.

  Parameters
  ----------
  log_scores, draw_scores : pandas.DataFrame
      The collected cells' rows.
  checks : pandas.DataFrame
      One row per cell, with ``structures``.
  k : int
      The members a vine mixture holds where the station allows.
  humidity : pandas.DataFrame, optional
      One row per station, ``L`` and test day, with ``saturated``
      (:func:`~npcc.experiments.application.runner.humidity_on_test_days`).
  members : pandas.DataFrame, optional
      The cells' ``members`` rows, for ``a1_members``.
  spread : pandas.DataFrame, optional
      The cells' ``corrected_pits`` rows, for ``pit_spread``.
  boot : Bootstrap, optional
      Every interval's replicates, seed and block.
  every : int, optional
      Also the draw scores' tables on every ``every``-th test day of a
      station, counted from its first, with the suffix ``_every<every>``:
      the days a run drawing at that stride scores.
  extra_block : int, optional
      With ``every``, also the every-``every``-th-day pairs with blocks of
      ``extra_block`` days beside the rule's (not deciding).
  first_days : pandas.Series, optional
      With ``every``, each station's first test day, by station and ``L``,
      where ``log_scores`` holds a window that may begin after it; the
      first of ``log_scores`` by default.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``a1_paired`` (every arm less the chain, and less each vine output,
      and corrected less uncorrected independence, the correction's worth,
      per ``L`` and score, with its date-block interval, ``a1_paired.csv``'s
      columns), ``table_a1a`` (each arm's equal-station mean and its
      difference from the chain, ``table_a1a.csv``'s columns),
      ``a1_structures`` (per ``L``, ``short_of_k``: the stations with
      fewer structures than ``possible``, the most a vine mixture of ``k``
      can hold on the three variables), ``a1_paired_first`` (each
      mixture's log score less its first member's, in ``a1_paired``'s
      columns), ``a1_same_margins`` (on the margins of corrected
      independence, every arm less it, each vine output less the chain, and
      the chain and ``vine-orders`` less each constant copula), given
      ``members``, ``a1_members`` (:func:`members_table`), given ``spread``,
      ``pit_spread`` (the SD of the PITs before and after the correction
      over the stations,
      :func:`~npcc.experiments.corrected.spread_summary`),
      ``a1_crps_margins`` (the CRPS of T, RH and p from the draws, every arm
      less the chain and less corrected independence) and, given
      ``humidity``, ``a1_paired_rh_lt100``: the log
      score's rows of ``a1_paired`` again without the days whose published
      humidity is 100 %, with ``n_cases_all``, the cases before they were
      left out; ``a1_station_scores``, each station's mean over its days
      (:func:`station_scores`).
  """
  long = [
    log_scores.assign(score="joint_nll", value=log_scores["joint_nll"])[_LONG]
  ]
  own = draw_scores[draw_scores["margins"] == "own"]
  for score in DRAW_SCORES:
    if score in own.columns:
      long.append(own.assign(score=score, value=own[score])[_LONG])
  frame = pd.concat(long, ignore_index=True)
  frame["issue"] = pd.to_datetime(frame["issue"]).astype("datetime64[ns]")
  paired: list[dict[str, object]] = []
  levels: list[dict[str, object]] = []
  for (length, score), group in frame.groupby(["context_length", "score"]):
    rows = _paired_rows(group, int(length), str(score), boot=boot)
    paired.extend(rows)
    chains = {r["primary"]: r for r in rows if r["reference"] == REFERENCE}
    station = group.groupby(["station", "arm"])["value"].mean().unstack("arm")
    for arm in station.columns:
      chain = chains.get(arm)
      levels.append(
        {
          "context_length": int(length),
          "score": score,
          "arm": arm,
          "units": int(station[arm].notna().sum()),
          "mean": float(station[arm].mean()),
          "chain_pairs": None if chain is None else chain["n_cases"],
          "diff_chain_mean": (
            None if chain is None else chain["primary_minus_reference"]
          ),
          "diff_chain_low": None if chain is None else chain["low"],
          "diff_chain_high": None if chain is None else chain["high"],
          "added_after_l365": True,
          "sign": SIGN,
          "note": "",
        }
      )
  # A vine mixture holds distinct structures only, and three variables admit
  # three regular vines, so a station is short only below the most it can
  # hold, not below ``k``.
  possible = _possible_members("vine", k, len(MODELED))
  short = (
    checks.assign(short=checks["structures"] < possible)
    .groupby("context_length")
    .agg(stations=("station", "nunique"), short_of_k=("short", "sum"))
    .reset_index()
    .assign(k=k, possible=possible)
  )
  out: dict[str, pd.DataFrame] = {
    "a1_paired": pd.DataFrame(paired),
    "table_a1a": pd.DataFrame(levels),
    "a1_structures": cast("pd.DataFrame", short),
  }
  out["a1_paired_first"] = _first_rows(frame, boot)
  if members is not None:
    out["a1_members"] = members_table(log_scores, members, boot)
  if spread is not None:
    out["pit_spread"] = spread_summary(spread, ["context_length"], "stations")
  out.update(_diagnostics(draw_scores, boot))
  out["a1_station_scores"] = station_scores(log_scores, draw_scores)
  if humidity is not None:
    out["a1_paired_rh_lt100"] = _unsaturated(frame, humidity, paired, boot)
  if every is not None:
    if first_days is None:
      first_days = _first_days(log_scores)
    out.update(_every_tables(draw_scores, first_days, every, boot, extra_block))
  return out


def variants_table(
  long: pd.DataFrame,
  variants: Sequence[tuple[str, Bootstrap]],
  pairs: Sequence[tuple[str, str]] | None = None,
) -> pd.DataFrame:
  """Paired differences with their intervals under several bootstraps.

  Each pair is ``a1_paired``'s: the same cases and estimate. Every variant
  draws its own replicates from its own seed, restarted for each pair, so
  one variant's intervals do not depend on which others are computed.

  Parameters
  ----------
  long : pandas.DataFrame
      One row per station, ``L``, issue, arm and score, with ``value``.
  variants : sequence of (str, Bootstrap)
      Each variant's label and settings.
  pairs : sequence of (str, str), optional
      The pairs; ``a1_paired``'s by default.

  Returns
  -------
  pandas.DataFrame
      One row per ``L``, score and pair: ``primary_minus_reference``,
      ``n_cases``, ``n_dates``, and per variant ``low_<label>``,
      ``high_<label>``, ``se_<label>`` and ``block_<label>``, the block
      length in dates.
  """
  rows: list[dict[str, object]] = []
  for key, group in long.groupby(["context_length", "score"]):
    length, score = cast("tuple[int, str]", key)
    wide = group.pivot_table(
      index=["station", "issue"], columns="arm", values="value"
    )
    arms = list(wide.columns)
    wanted = pairs
    if wanted is None:
      wanted = _pairs(arms, (REFERENCE, *_VINES), (CORRECTION_PAIR, *NOZ_PAIRS))
    for arm, reference in wanted:
      if arm not in wide.columns or reference not in wide.columns:
        continue
      both = wide[[arm, reference]].dropna()
      if both.empty:
        continue
      stations = both.index.get_level_values("station").to_numpy()
      issues = both.index.get_level_values("issue").to_numpy()
      diff = (both[arm] - both[reference]).to_numpy(dtype=np.float64)
      n_dates = len(np.unique(issues))
      row: dict[str, object] = {
        "context_length": int(length),
        "score": score,
        "primary": arm,
        "reference": reference,
        "n_cases": len(diff),
        "n_dates": n_dates,
      }
      for label, boot in variants:
        mean, low, high, se = date_block_summary(
          stations,
          issues,
          diff,
          seed=boot.seed,
          n_boot=boot.n_boot,
          block=boot.block,
        )
        row["primary_minus_reference"] = mean
        row[f"block_{label}"] = boot.block or max(
          1, round(n_dates ** (1.0 / 3.0))
        )
        row.update({f"low_{label}": low, f"high_{label}": high})
        row[f"se_{label}"] = se
      rows.append(row)
  return pd.DataFrame(rows)


def _logs_long(log_scores: pd.DataFrame) -> pd.DataFrame:
  """The log scores as ``variants_table`` reads them."""
  long = log_scores.assign(
    issue=pd.to_datetime(log_scores["issue"]).astype("datetime64[ns]"),
    score="joint_nll",
    value=log_scores["joint_nll"],
  )
  return cast("pd.DataFrame", long[_LONG])


def blocks_table(
  log_scores: pd.DataFrame, block: int, boot: Bootstrap | None = None
) -> pd.DataFrame:
  """``a1_paired``'s log-score pairs with a second block length beside.

  The estimates, pairs, seed and replicates are ``a1_paired``'s; the
  intervals and standard errors are given with the blocks of ``boot`` (the
  rule, ``_rule``) and with blocks of ``block`` days. The second set does
  not decide.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      The collected cells' rows.
  block : int
      The second block length, in days.
  boot : Bootstrap, optional
      The replicates, seed and first block length.

  Returns
  -------
  pandas.DataFrame
      One row per ``L`` and pair: ``primary_minus_reference``, ``n_cases``,
      ``rule_block`` (the first block length), ``low_rule``,
      ``high_rule``, ``se_rule``, ``low_<block>``, ``high_<block>``,
      ``se_<block>`` and ``note``.
  """
  boot = boot or Bootstrap()
  table = variants_table(
    _logs_long(log_scores),
    [("rule", boot), (str(block), replace(boot, block=block))],
  )
  table = table.rename(columns={"block_rule": "rule_block"}).drop(
    columns=[f"block_{block}", "n_dates"]
  )
  table["note"] = f"blocks of {block} days do not decide"
  return table


def seeds_table(
  log_scores: pd.DataFrame, seeds: Sequence[int], boot: Bootstrap | None = None
) -> pd.DataFrame:
  """``a1_paired``'s log-score pairs with their intervals under other seeds.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      The collected cells' rows.
  seeds : sequence of int
      The seeds, ``boot``'s first.
  boot : Bootstrap, optional
      The replicates and block length.

  Returns
  -------
  pandas.DataFrame
      :func:`variants_table`'s columns, one variant per seed, labeled
      ``seed<seed>``.
  """
  boot = boot or Bootstrap()
  return variants_table(
    _logs_long(log_scores),
    [(f"seed{seed}", replace(boot, seed=seed)) for seed in seeds],
  )


def _first_days(log_scores: pd.DataFrame) -> pd.Series:
  """Each station's first test day, by station and ``L``."""
  issue = pd.to_datetime(log_scores["issue"]).astype("datetime64[ns]")
  keys = [log_scores["station"], log_scores["context_length"]]
  return cast("pd.Series", issue.groupby(keys).min().rename("first"))


def _every_tables(
  draw_scores: pd.DataFrame,
  first_days: pd.Series,
  every: int,
  boot: Bootstrap | None,
  extra_block: int | None = None,
) -> dict[str, pd.DataFrame]:
  """The draw scores' tables on every ``every``-th test day of a station.

  With ``extra_block`` (in days), also their pairs with blocks of
  ``extra_block // every`` dates beside the rule's, which do not decide.
  """
  draws = draw_scores.assign(
    issue=pd.to_datetime(draw_scores["issue"]).astype("datetime64[ns]")
  ).join(first_days, on=["station", "context_length"])
  days = (draws["issue"] - draws["first"]).dt.days
  kept = cast("pd.DataFrame", draws[days % every == 0].drop(columns="first"))
  own = kept[kept["margins"] == "own"]
  paired: list[dict[str, object]] = []
  for score in (c for c in DRAW_SCORES if c in own.columns):
    long = own.assign(score=score, value=own[score])[_LONG]
    for length, group in long.groupby("context_length"):
      paired.extend(_paired_rows(group, int(length), score, boot=boot))
  suffix = f"_every{every}"
  out = {f"a1_paired{suffix}": pd.DataFrame(paired)}
  for name, table in _diagnostics(kept, boot).items():
    out[name + suffix] = table
  if extra_block is not None:
    base = boot or Bootstrap()
    dates = max(1, extra_block // every)
    long = pd.concat(
      [
        own.assign(score=score, value=own[score])[_LONG]
        for score in DRAW_SCORES
        if score in own.columns
      ],
      ignore_index=True,
    )
    table = variants_table(
      long, [("rule", base), (str(extra_block), replace(base, block=dates))]
    )
    table["note"] = (
      f"blocks of {extra_block} days ({dates} dates) do not decide"
    )
    out[f"a1_paired{suffix}_blocks{extra_block}"] = table
  return out


#: The mixtures whose members :func:`members_table` reads.
MEMBER_ARMS = (REFERENCE, NOZ_CHAIN, "vine-orders", "vine-onedir")


def members_table(
  log_scores: pd.DataFrame,
  members: pd.DataFrame,
  boot: Bootstrap | None = None,
) -> pd.DataFrame:
  """Each member's log score, and the mixture's less it, per ``L``.

  A member's log score is that of the corrected independence copula (the
  margins and the correction) less the member's copula log density.

  Parameters
  ----------
  log_scores, members : pandas.DataFrame
      The collected cells' rows.
  boot : Bootstrap, optional
      The intervals' replicates, seed and block.

  Returns
  -------
  pandas.DataFrame
      One row per ``L``, mixture of :data:`MEMBER_ARMS` and member, the
      chain's by its order (``member`` is its ``described`` order) and a
      vine's by its index: ``stations``, ``mean`` (the equal-station mean
      of the member's log score), and ``mixture_minus_member`` with its
      date-block interval (``low``, ``high``) and ``n_cases``.
  """
  keys = ["station", "context_length", "issue"]

  def indexed(rows: pd.DataFrame, column: str) -> pd.Series:
    rows = rows.assign(
      issue=pd.to_datetime(rows["issue"]).astype("datetime64[ns]")
    )
    return cast("pd.Series", rows.set_index(keys)[column])

  base = indexed(log_scores[log_scores["arm"] == INDEPENDENCE], "joint_nll")
  out: list[dict[str, object]] = []
  for arm in MEMBER_ARMS:
    mixture = indexed(log_scores[log_scores["arm"] == arm], "joint_nll")
    own = members[members["arm"] == arm]
    label = "described" if arm in (REFERENCE, NOZ_CHAIN) else "member"
    names = own[label].astype(str)
    for (length, name), rows in own.groupby(
      [own["context_length"], names], sort=False
    ):
      member = (base - indexed(rows, "copula_logpdf")).dropna()
      wide = pd.DataFrame(
        {"mixture": mixture.reindex(member.index), "member": member}
      ).dropna()
      wide.index = wide.index.droplevel("context_length")
      row = paired_difference(
        wide,
        "mixture",
        "member",
        context_length=int(cast("int", length)),
        score="joint_nll",
        margins="own",
        boot=boot,
      )
      out.append(
        {
          "context_length": int(cast("int", length)),
          "decomposition": arm,
          "member": name,
          "stations": int(rows["station"].nunique()),
          "mean": float(member.groupby(level="station").mean().mean()),
          "mixture_minus_member": row["mean"],
          "low": row["low"],
          "high": row["high"],
          "n_cases": row["n_cases"],
        }
      )
  return pd.DataFrame(out)


def _first_rows(
  frame: pd.DataFrame, boot: Bootstrap | None = None
) -> pd.DataFrame:
  """Each mixture's log score less its first member's, per ``L``."""
  logs = frame[frame["score"] == "joint_nll"]
  rows: list[dict[str, object]] = []
  for length, group in logs.groupby("context_length"):
    arms = set(group["arm"])
    pairs = [
      (arm.removesuffix(FIRST), arm)
      for arm in sorted(arms)
      if arm.endswith(FIRST) and arm.removesuffix(FIRST) in arms
    ]
    rows.extend(_paired_rows(group, int(length), "joint_nll", pairs, boot=boot))
  return pd.DataFrame(rows)


def _unsaturated(
  frame: pd.DataFrame,
  humidity: pd.DataFrame,
  paired: list[dict[str, object]],
  boot: Bootstrap | None = None,
) -> pd.DataFrame:
  """The log score's pairs without the days of 100 % published humidity."""
  keys = ["station", "context_length", "issue"]
  wet = humidity.loc[humidity["saturated"], keys].copy()
  wet["issue"] = pd.to_datetime(wet["issue"]).astype("datetime64[ns]")
  wet["saturated"] = True
  logs = frame[frame["score"] == "joint_nll"].merge(wet, on=keys, how="left")
  dry = logs[logs["saturated"].isna()].drop(columns="saturated")
  all_cases = {
    (r["context_length"], r["primary"], r["reference"]): r["n_cases"]
    for r in paired
    if r["score"] == "joint_nll"
  }
  rows = []
  for length, group in dry.groupby("context_length"):
    for row in _paired_rows(group, int(length), "joint_nll", boot=boot):
      key = (row["context_length"], row["primary"], row["reference"])
      rows.append({**row, "n_cases_all": all_cases.get(key)})
  return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
  """Fit every finished cell of the run not yet ``DONE`` under ``--out``.

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      The exit status.

  Raises
  ------
  ValueError
      If ``--out`` lies inside ``--run``.
  """
  out = cast("Path", args.out).resolve()
  run_dir = cast("Path", args.run).resolve()
  if out == run_dir or run_dir in out.parents:
    raise ValueError(f"--out must lie outside the run {run_dir}; got {out}")
  cfg = load_config(args.config)
  if args.backend is not None:
    cfg = cfg.with_backend(args.backend)
  check_unsealed(cfg.selection.test[1], "the corrected stage")
  device = torch.device(args.device)
  stations = None if args.stations is None else tuple(args.stations)
  cells = application_cells(cfg, stations)
  if args.context_lengths is not None:
    cells = [c for c in cells if c.context_length in args.context_lengths]
  if args.shard is not None:
    index, count = (int(v) for v in args.shard.split("/"))
    cells = [c for i, c in enumerate(cells) if i % count == index]
  if args.dry_run:
    return _plan(cells, run_dir, out)
  arms = [CHAIN, VINE_ARM, CONSTANT_VINE, CONSTANT_GAUSSIAN]
  if args.noz:
    arms.insert(1, NOZ_CHAIN)
  chronological = backend_spec(args.learner).requires_chronological_history
  (out / "cells").mkdir(parents=True, exist_ok=True)
  replace_text(
    out / "corrected.json",
    json.dumps(
      {
        "config": str(args.config),
        "run": str(run_dir),
        "backend": cfg.backend,
        "learner": args.learner,
        "corrected": not chronological,
        "correction_folds": args.correction_folds,
        "hfunc_folds": args.hfunc_folds,
        "draw_groups": args.draw_groups,
        "arms": arms,
        "commit": code_provenance()["npcc_commit"],
      },
      indent=2,
    )
    + "\n",
  )
  for cell in cells:
    source = run_dir / "cells" / cell.key
    dest = out / "cells" / cell.key
    if (dest / "DONE").exists() or not (source / "DONE").exists():
      continue
    controls = learner_controls(cfg, cell, args.learner, device, args.s1_config)
    settings = CorrectedSettings(
      controls=controls,
      correct=not chronological,
      correction_folds=args.correction_folds,
      hfunc_folds=args.hfunc_folds,
      arms=tuple(arms),
    )
    train_issue = None
    if args.training_from is not None:
      stored = cast("Path", args.training_from) / "cells" / cell.key
      with np.load(stored / "draws.npz") as arrays:
        train_issue = arrays["train_issue"]
    result = a1_cell(
      cfg,
      cell,
      source,
      settings=settings,
      device=device,
      knots=knot_levels(cfg, cell.context_length),
      train_issue=train_issue,
      no_draws=tuple(args.no_draws),
      draw_groups=args.draw_groups,
    )
    write_cell(dest, result, args.format)
    logger.info(
      "%s: %.1f s on %s",
      cell.key,
      result.checks["seconds"],
      result.checks["device_name"],
    )
  return 0


def write_cell(
  dest: Path, result: A1Cell, fmt: str, *, pits: bool = True
) -> None:
  """Write one cell's tables, arrays, check and ``DONE``, the last.

  Parameters
  ----------
  dest : pathlib.Path
      The cell's folder, created where missing.
  result : A1Cell
      The cell.
  fmt : {"csv", "parquet"}
      The tables' format.
  pits : bool, default=True
      Also store in ``draws.npz`` the copula's PITs of the observations:
      ``v_train`` at the fitted training rows and ``v_test`` at the test
      rows (corrected where the cell is), their issue times
      ``train_issue`` and ``test_issue``, and ``pit_variables``, the
      columns' names. Nothing else written depends on it.
  """
  dest.mkdir(parents=True, exist_ok=True)
  for name, frame in zip(
    TABLES,
    (
      result.log_scores,
      result.draw_scores,
      result.members,
      result.spread,
      result.timing,
    ),
    strict=True,
  ):
    write_table(frame, dest / name, fmt)
  arrays = {k: v.astype(np.float32) for k, v in result.draws.items()}
  if pits:
    data = result.fit.data
    arrays.update(
      v_train=result.fit.v_train,
      v_test=result.fit.v_test,
      train_issue=result.issue[data.fitted_rows],
      test_issue=result.issue[np.asarray(data.test, dtype=np.int64)],
      pit_variables=np.array(MODELED),
    )
  np.savez(dest / "draws.npz", allow_pickle=False, **arrays)
  replace_text(
    dest / "check.json",
    json.dumps(result.checks, indent=2, default=str) + "\n",
  )
  replace_text(dest / "DONE", "")


def _plan(cells: Sequence[Cell], run_dir: Path, out: Path) -> int:
  """Print what ``run`` would fit, from file names alone.

  A cell needs its run's ``DONE`` and the two arrays it reads; no array is
  opened.
  """
  needed = ("DONE", "predictions.npz", "draws.npz")
  missing = [
    c.key
    for c in cells
    if not all((run_dir / "cells" / c.key / name).exists() for name in needed)
  ]
  done = [c.key for c in cells if (out / "cells" / c.key / "DONE").exists()]
  lengths = sorted({c.context_length for c in cells})
  print(
    f"plan: {len(cells)} cells (L = {lengths}), {len(done)} already done, "
    f"{len(missing)} without inputs; out {out} "
    f"({'exists' if out.exists() else 'new'})"
  )
  for key in missing:
    print(f"missing inputs: {key}")
  return 1 if missing else 0


def _window_spread(
  spread: pd.DataFrame,
  cells: Sequence[Path],
  run_dir: Path,
  window: tuple[np.datetime64, np.datetime64],
) -> pd.DataFrame:
  """The cells' PIT spread with its test rows over a window's days alone.

  A cell stores the spread over all its test days. The corrected PITs of
  each are in its ``draws.npz``, the margins' own in the margins' run.
  """
  frames = [spread[spread["split"] != "test"]]
  for path in cells:
    case = json.loads((path / "check.json").read_text())
    with np.load(path / "draws.npz") as arrays:
      corrected, issue = arrays["v_test"], arrays["test_issue"]
    with np.load(run_dir / "cells" / path.name / "predictions.npz") as arrays:
      test = arrays["test"]
      own, own_issue = copula_data(arrays["pits"])[test], arrays["issue"][test]
    if not np.array_equal(issue, own_issue):
      raise ValueError(
        f"--run must hold the margins cell {path.name} was computed on; got "
        f"{len(own_issue)} test days against {len(issue)}"
      )
    day = issue.astype("datetime64[D]")
    kept = (day >= window[0]) & (day <= window[1])
    for source, values in (("corrected", corrected), ("uncorrected", own)):
      rows = pd.DataFrame(pit_spread(values[kept])).assign(
        station=case["station"],
        context_length=case["context_length"],
        source=source,
        split="test",
      )
      frames.append(cast("pd.DataFrame", rows[spread.columns]))
  return cast("pd.DataFrame", pd.concat(frames, ignore_index=True))


def collect(args: argparse.Namespace) -> int:
  """Stack the finished cells' tables at ``--out`` and write the summary.

  With ``--between``, every table of test days holds the window's days
  alone; ``timing`` and ``checks`` stay each cell's own record, of all its
  days, and ``--every`` still counts from a station's first test day.

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      The exit status.

  Raises
  ------
  ValueError
      If ``--out`` holds no finished cell, or ``--between`` comes without
      ``--run``.
  """
  out = cast("Path", args.out)
  done = sorted(p.parent for p in (out / "cells").glob("*/DONE"))
  if not done:
    raise ValueError(f"--out must hold finished cells; got none in {out}")
  read = pd.read_csv if args.format == "csv" else pd.read_parquet
  frames: dict[str, pd.DataFrame] = {}
  for name in TABLES:
    frames[name] = pd.concat(
      [read(p / f"{name}.{args.format}") for p in done], ignore_index=True
    )
  check_dates(frames["log_scores"]["issue"], "collect")
  first_days = _first_days(frames["log_scores"])
  if args.between is not None:
    if args.run is None:
      raise ValueError(
        "--run must name the margins' run when --between is given: the "
        "window's spread of the margins' own PITs is read from it; got none"
      )
    first, last = (np.datetime64(d, "D") for d in args.between)
    frames["corrected_pits"] = _window_spread(
      frames["corrected_pits"], done, args.run, (first, last)
    )
    for name in ("log_scores", "draw_scores", "members"):
      day = pd.to_datetime(frames[name]["issue"]).to_numpy("datetime64[D]")
      frames[name] = frames[name][(day >= first) & (day <= last)]
  checks = pd.json_normalize(
    [json.loads((p / "check.json").read_text()) for p in done]
  )
  frames["checks"] = checks
  for name, frame in frames.items():
    write_table(frame, out / name, args.format)
  cfg = load_config(args.config)
  if args.backend is not None:
    cfg = cfg.with_backend(args.backend)
  cells = sorted(
    {
      (int(c), int(length))
      for c, length in zip(
        checks["station"], checks["context_length"], strict=True
      )
    }
  )
  humidity = humidity_on_test_days(cfg, [Cell(*c) for c in cells])
  tables = summarize(
    frames["log_scores"],
    frames["draw_scores"],
    checks,
    cfg.k,
    humidity,
    members=frames["members"],
    spread=frames["corrected_pits"],
    boot=Bootstrap(n_boot=args.n_boot, seed=args.seed, block=args.block),
    every=args.every,
    extra_block=args.extra_block,
    first_days=first_days,
  )
  if args.extra_seeds:
    tables["a1_paired_seeds"] = seeds_table(
      frames["log_scores"],
      [args.seed, *args.extra_seeds],
      Bootstrap(n_boot=args.n_boot, seed=args.seed, block=args.block),
    )
  if args.extra_block is not None:
    tables[f"a1_paired_blocks{args.extra_block}"] = blocks_table(
      frames["log_scores"],
      args.extra_block,
      Bootstrap(n_boot=args.n_boot, seed=args.seed, block=args.block),
    )
  for name, frame in tables.items():
    frame.to_csv(out / f"{name}.csv", index=False)
  logger.info("%d cells collected under %s", len(done), out)
  return 0


def main(argv: Sequence[str] | None = None) -> int:
  """Run the command line.

  Parameters
  ----------
  argv : sequence of str, or None
      The arguments; ``None`` reads ``sys.argv``.

  Returns
  -------
  int
      The exit status.
  """
  parser = argparse.ArgumentParser(
    prog="python -m npcc.experiments.application.corrected",
    description=(__doc__ or "").split("\n")[0],
  )
  sub = parser.add_subparsers(dest="command", required=True)
  p = sub.add_parser("run", help="fit every finished cell not yet done")
  p.add_argument("--config", type=Path, required=True)
  p.add_argument("--run", type=Path, required=True)
  p.add_argument("--learner", required=True)
  p.add_argument(
    "--backend", help="the margins' learner, as the run was given it"
  )
  p.add_argument("--s1-config", type=Path)
  p.add_argument("--correction-folds", type=int, default=5)
  p.add_argument("--hfunc-folds", type=int, default=10)
  p.add_argument("--noz", action="store_true")
  p.add_argument(
    "--training-from",
    type=Path,
    help="a corrected run whose cells' training days every fit must read",
  )
  p.add_argument(
    "--no-draws",
    nargs="*",
    default=[],
    help="arms not drawn from, by their table names; their log scores stay",
  )
  p.add_argument(
    "--draw-groups",
    type=int,
    default=1,
    help="draw the scored days in this many groups, each every n-th day",
  )
  p.add_argument("--stations", type=int, nargs="+")
  p.add_argument("--context-lengths", type=int, nargs="+")
  p.add_argument("--shard")
  p.add_argument(
    "--dry-run", action="store_true", help="print the plan, fit nothing"
  )
  p.add_argument("--device", default="cuda")
  p.add_argument("--format", default="csv", choices=["csv", "parquet"])
  p.add_argument("--out", type=Path, required=True)
  c = sub.add_parser("collect", help="stack the cells and write the tables")
  c.add_argument("--config", type=Path, required=True)
  c.add_argument("--backend")
  c.add_argument("--n-boot", type=int, default=10_000)
  c.add_argument("--seed", type=int, default=2026)
  c.add_argument(
    "--block", type=int, help="block length; n_dates ** (1 / 3) by default"
  )
  c.add_argument(
    "--every", type=int, help="also the draw scores on every n-th test day"
  )
  c.add_argument(
    "--extra-seeds",
    type=int,
    nargs="*",
    default=[],
    help="also the log-score pairs' intervals with these seeds",
  )
  c.add_argument(
    "--between",
    nargs=2,
    help="only the test days from the first date to the second, inclusive",
  )
  c.add_argument(
    "--run",
    type=Path,
    help="the margins' run of the cells, which --between reads",
  )
  c.add_argument(
    "--extra-block",
    type=int,
    help="also the log-score pairs with blocks of this many days (not "
    "deciding)",
  )
  c.add_argument("--format", default="csv", choices=["csv", "parquet"])
  c.add_argument("--out", type=Path, required=True)
  args = parser.parse_args(argv)
  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
  )
  try:
    return {"run": run, "collect": collect}[args.command](args)
  except ValueError as error:
    parser.error(str(error))
  return 2


if __name__ == "__main__":
  sys.exit(main())
