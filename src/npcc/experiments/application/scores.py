"""Scores of the weather forecasts on three measured and two derived scales.

Every score is negatively oriented. The joint log score is read on the three
measured variables, whose joint density the model has, at every test issue
and for every arm. The draws, which the sampled arms have at the scored
issues only, give the energy and variogram scores of the three measured
variables (``energy``, ``variogram``), the reported ones, and of all five
(``energy_all``, ``variogram_all``), each variable divided by its training
standard deviation first; the dew point and the mixing ratio, functions of
the measured three, also get their CRPS
(:func:`~npcc.experiments.scores.crps_sample`) in their own units. Every
draw score is a fair estimate. The centered variogram score
(:data:`CENTERED`), each variable less its training mean as well, is read
from the stored draws (:mod:`npcc.experiments.application.rescore`). The margins, which every arm shares, are
scored on their own, by the CRPS of their read-out's quantile function
(:func:`~npcc.experiments.scores.crps_quantiles` on a grid reaching into
both tails) and their PITs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import numpy as np
import pandas as pd

from npcc.experiments.application.derived import physical_violations
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.scores import (
  crps_sample,
  energy_score,
  variogram_score,
)

#: Every variable a draw holds: the modeled ones, then the derived ones.
VARIABLES = MODELED + DERIVED
#: The columns of a case: one station's issue at one context length.
CASE = ["station", "context_length", "issue"]
#: The draw scores every other sampled arm is compared with the primary on,
#: beside the log score, which every arm is.
DRAW_PAIRED = (
  "energy",
  "variogram",
  "energy_all",
  "variogram_all",
  *(f"crps_{v.removeprefix('obs:')}" for v in DERIVED),
)
#: The variogram score of (T, RH, p) with each variable less its training
#: mean and divided by its training standard deviation; the main table's,
#: chosen after the results at ``L = 365``, where ``variogram``, divided
#: only, compares the offsets between the variables rather than their
#: spread.
CENTERED = "variogram_centered"
#: The second paired arm, put first against independence alone.
CHAIN = "chain-mixture"
#: The chain mixture's first member, the chain along its first order.
CHAIN_MEMBER = "chain"
#: The arm :data:`CHAIN` is paired with.
INDEPENDENCE = "independence"
#: The scores the chain mixture is paired with independence on, besides the
#: log score.
CHAIN_PAIRED = (
  "energy",
  "variogram",
  *(f"crps_{v.removeprefix('obs:')}" for v in DERIVED),
)


def crps_column(variable: str) -> str:
  """The column of a variable's CRPS from draws, e.g. ``crps_air_temperature``.

  Parameters
  ----------
  variable : str
      The response, as named in ``y.nc``.

  Returns
  -------
  str
      ``crps_`` and the name without its ``obs:`` prefix.
  """
  return "crps_" + variable.removeprefix("obs:")


def score_draws(
  observed: np.ndarray, draws: np.ndarray, scale: np.ndarray
) -> pd.DataFrame:
  """Score one arm's draws at the scored issues of a cell.

  Parameters
  ----------
  observed : numpy.ndarray, shape (n, 5)
      The observations, in the order of :data:`VARIABLES`.
  draws : numpy.ndarray, shape (n, m, 5)
      Each issue's draws, on the observations' scales.
  scale : numpy.ndarray, shape (5,)
      Training standard deviations for the multivariate scores.

  Returns
  -------
  pandas.DataFrame
      One row per issue: the energy and variogram scores on the measured
      three variables, the reported ones, and on all five (``_all``), each
      derived variable's CRPS, and the share of draws breaking each
      physical check.

  Raises
  ------
  ValueError
      If the shapes or scales are wrong, or a score is not finite.
  """
  n, _, d = draws.shape
  if observed.shape != (n, len(VARIABLES)) or d != len(VARIABLES):
    raise ValueError(
      f"observed and draws must have shapes (n, 5) and (n, m, 5); got "
      f"{observed.shape} and {draws.shape}"
    )
  if scale.shape != (d,) or not (np.isfinite(scale) & (scale > 0)).all():
    raise ValueError(
      f"Training scales must be five positive finite values; got {scale}"
    )
  x, y = draws / scale, observed / scale
  measured = len(MODELED)
  table = {
    "energy": energy_score(x[..., :measured], y[:, :measured]),
    "variogram": variogram_score(x[..., :measured], y[:, :measured]),
    "energy_all": energy_score(x, y),
    "variogram_all": variogram_score(x, y),
  }
  for j, variable in enumerate(VARIABLES[measured:], start=measured):
    table[crps_column(variable)] = crps_sample(draws[..., j], observed[:, j])
  for check, counts in physical_violations(draws, VARIABLES).items():
    table[f"violation_{check}"] = counts / draws.shape[1]
  frame = pd.DataFrame(table)
  if not np.isfinite(frame.to_numpy()).all():
    raise ValueError("Weather scores must be finite; got nonfinite results")
  return frame


def uniformity(pit: np.ndarray) -> dict[str, float]:
  """How far a sample of PITs is from uniform.

  Parameters
  ----------
  pit : numpy.ndarray, shape (n,)
      PITs.

  Returns
  -------
  dict of str to float
      ``n``; the standard deviation, ``1 / sqrt(12)`` for uniform PITs; the
      shares inside the central 50 % and outside the central 90 %; and the
      Kolmogorov-Smirnov distance to the uniform.
  """
  u = np.sort(pit)
  n = len(u)
  ranks = np.arange(1, n + 1) / n
  return {
    "n": float(n),
    "sd": float(u.std()),
    "central_50": float(np.mean((u > 0.25) & (u < 0.75))),
    "outer_10": float(np.mean((u < 0.05) | (u > 0.95))),
    "ks": float(np.max(np.maximum(ranks - u, u - (ranks - 1.0 / n)))),
  }


@dataclass(frozen=True)
class Bootstrap:
  """The settings of a date-block interval (:func:`date_block_interval`).

  Attributes
  ----------
  n_boot : int, default=10_000
      Replicates.
  seed : int, default=2026
      Seed of the resampling.
  block : int, optional
      The block length; ``None`` takes ``round(n_dates ** (1 / 3))``.
  """

  n_boot: int = 10_000
  seed: int = 2026
  block: int | None = None


def date_block_counts(
  n_dates: int,
  *,
  n_boot: int,
  rng: np.random.Generator,
  block: int | None = None,
) -> np.ndarray:
  """How often each date is drawn, per replicate of a circular block bootstrap.

  The dates are taken in calendar order and closed into a circle. Each
  replicate draws ``ceil(n_dates / b)`` blocks of ``b = round(n_dates **
  (1 / 3))`` consecutive dates (at least one), each starting at a uniform
  date and wrapping from the last date to the first, and keeps the first
  ``n_dates`` dates drawn.

  Parameters
  ----------
  n_dates : int
      The number of distinct dates.
  n_boot : int
      Replicates.
  rng : numpy.random.Generator
      The source of the block starts.
  block : int, optional
      The block length ``b``; ``None`` takes ``round(n_dates ** (1 / 3))``.

  Returns
  -------
  numpy.ndarray, shape (n_boot, n_dates)
      Each replicate's count of each date; every row sums to ``n_dates``.
  """
  if n_dates < 1 or n_boot < 1:
    raise ValueError(
      f"n_dates and n_boot must be positive; got {n_dates} and {n_boot}"
    )
  if block is None:
    block = max(1, round(n_dates ** (1.0 / 3.0)))
  elif block < 1:
    raise ValueError(f"block must be positive; got {block}")
  n_blocks = -(-n_dates // block)
  starts = rng.integers(n_dates, size=(n_boot, n_blocks))
  drawn = (starts[..., None] + np.arange(block)) % n_dates
  drawn = drawn.reshape(n_boot, -1)[:, :n_dates]
  counts = np.zeros((n_boot, n_dates))
  np.add.at(counts, (np.arange(n_boot)[:, None], drawn), 1.0)
  return counts


@lru_cache(maxsize=4)
def _resamples(
  n_dates: int, n_stations: int, n_boot: int, seed: int, block: int | None
) -> tuple[np.ndarray, np.ndarray]:
  """How often each replicate draws each date, then each station.

  They depend on the sizes and the settings alone, so every comparison of a
  table on the same stations and dates reads one read-only pair.
  """
  rng = np.random.default_rng(seed)
  counts = date_block_counts(n_dates, n_boot=n_boot, rng=rng, block=block)
  picks = rng.integers(n_stations, size=(n_boot, n_stations))
  weight = np.zeros((n_boot, n_stations))
  np.add.at(weight, (np.arange(n_boot)[:, None], picks), 1.0)
  counts.setflags(write=False)
  weight.setflags(write=False)
  return counts, weight


def date_block_summary(
  stations: np.ndarray,
  dates: np.ndarray,
  values: np.ndarray,
  *,
  seed: int = 2026,
  n_boot: int = 10_000,
  block: int | None = None,
) -> tuple[float, float, float, float]:
  """The equal-station mean, a 95% block bootstrap interval and its SE.

  Stations share the weather on a date, so the dates are resampled once per
  replicate, for every station at once: circular blocks over the sorted
  distinct dates of all stations (:func:`date_block_counts`). Each replicate
  then resamples the stations with replacement and averages, over them,
  each station's mean over the dates drawn, a date drawn twice counting
  twice. A date a station has no value on contributes nothing to that
  station; a block runs on through it, since the blocks are laid on the
  dates of every station. A station none of whose dates is drawn is left
  out of that replicate. The interval is the replicates' 2.5 % and 97.5 %
  quantiles; it ignores dependence that outlasts a block, so it is
  exploratory.

  Parameters
  ----------
  stations : numpy.ndarray, shape (n,)
      Each value's station.
  dates : numpy.ndarray, shape (n,)
      Each value's date; any type with an order, such as ``datetime64[D]``.
  values : numpy.ndarray, shape (n,)
      One value per station and date, such as a paired score difference.
  seed : int, default=2026
      Seed of the resampling: the dates, then the stations.
  n_boot : int, default=10_000
      Replicates.
  block : int, optional
      The block length, as :func:`date_block_counts` takes it.

  Returns
  -------
  mean, low, high, se : float
      ``mean`` is the mean over stations of each station's mean, ``low``
      and ``high`` the interval, ``se`` the replicates' standard deviation;
      ``nan`` throughout for an empty input or a non-finite value.

  Raises
  ------
  ValueError
      If the arrays are not one-dimensional and of one length, or a station
      has two values on one date.
  """
  stations, dates = np.asarray(stations), np.asarray(dates)
  values = np.asarray(values, dtype=np.float64)
  if (
    values.ndim != 1
    or stations.shape != values.shape
    or dates.shape != values.shape
  ):
    raise ValueError(
      f"stations, dates and values must be one-dimensional and of one "
      f"length; got shapes {stations.shape}, {dates.shape} and "
      f"{values.shape}"
    )
  nan = float("nan")
  if not len(values) or not np.isfinite(values).all():
    return nan, nan, nan, nan
  station_ids, station = np.unique(stations, return_inverse=True)
  date_ids, date = np.unique(dates, return_inverse=True)
  n_stations, n_dates = len(station_ids), len(date_ids)
  present = np.zeros((n_stations, n_dates))
  np.add.at(present, (station, date), 1.0)
  if (present > 1.0).any():
    raise ValueError(
      f"values must hold one value per station and date; got "
      f"{int((present > 1.0).sum())} repeated (station, date) pairs"
    )
  table = np.zeros((n_stations, n_dates))
  table[station, date] = values
  mean = float((table.sum(axis=1) / present.sum(axis=1)).mean())
  counts, picked = _resamples(n_dates, n_stations, n_boot, seed, block)
  drawn = counts @ present.T
  totals = counts @ table.T
  station_means = np.divide(
    totals, drawn, out=np.zeros_like(totals), where=drawn > 0.0
  )
  weight = picked * (drawn > 0.0)
  kept = weight.sum(axis=1)
  replicates = np.divide(
    (weight * station_means).sum(axis=1),
    kept,
    out=np.full(n_boot, np.nan),
    where=kept > 0.0,
  )
  low, high = np.nanquantile(replicates, [0.025, 0.975])
  return mean, float(low), float(high), float(np.nanstd(replicates, ddof=1))


def date_block_interval(
  stations: np.ndarray,
  dates: np.ndarray,
  values: np.ndarray,
  *,
  seed: int = 2026,
  n_boot: int = 10_000,
  block: int | None = None,
) -> tuple[float, float, float]:
  """The equal-station mean and a 95% block bootstrap interval over dates.

  The interval of :func:`date_block_summary`, without its standard error.

  Parameters
  ----------
  stations, dates, values : numpy.ndarray, shape (n,)
      As :func:`date_block_summary` takes them.
  seed : int, default=2026
      Seed of the resampling.
  n_boot : int, default=10_000
      Replicates.
  block : int, optional
      The block length, as :func:`date_block_counts` takes it.

  Returns
  -------
  mean, low, high : float
      As :func:`date_block_summary` gives them.
  """
  mean, low, high, _ = date_block_summary(
    stations, dates, values, seed=seed, n_boot=n_boot, block=block
  )
  return mean, float(low), float(high)


def paired_difference(
  wide: pd.DataFrame,
  minuend: str,
  subtrahend: str,
  *,
  context_length: int,
  score: str,
  margins: str,
  boot: Bootstrap | None = None,
) -> dict[str, object]:
  """One arm less another, paired within a case, with its interval.

  Parameters
  ----------
  wide : pandas.DataFrame
      One row per case of one ``L``, indexed by ``station`` and ``issue``,
      one column per arm, each holding ``score``.
  minuend : str
      The arm the difference starts from.
  subtrahend : str
      The arm taken from it.
  context_length : int
      The ``L`` of ``wide``, written in the row.
  score : str
      The score ``wide`` holds, written in the row.
  margins : str
      The margins the score was read on, written in the row.
  boot : Bootstrap, optional
      The interval's replicates, seed and block; the defaults of
      :func:`date_block_interval` without it.

  Returns
  -------
  dict of str to object
      ``context_length``, ``score``, ``margins``, ``minuend``,
      ``subtrahend``; ``n_cases``, the rows of ``wide``, and
      ``nonfinite``, those whose difference is not finite (the interval is
      then ``nan``); each side's equal-station mean (``minuend_mean``,
      ``subtrahend_mean``); and the difference's mean with its date-block
      interval (``mean``, ``low``, ``high``; :func:`date_block_interval`
      at its defaults).
  """
  stations = wide.index.get_level_values("station").to_numpy()
  issues = wide.index.get_level_values("issue").to_numpy()
  diff = (wide[minuend] - wide[subtrahend]).to_numpy(dtype=np.float64)
  boot = boot or Bootstrap()
  mean, low, high = date_block_interval(
    stations,
    issues,
    diff,
    seed=boot.seed,
    n_boot=boot.n_boot,
    block=boot.block,
  )
  means = wide[[minuend, subtrahend]].groupby(level="station").mean().mean()
  return {
    "context_length": context_length,
    "score": score,
    "margins": margins,
    "minuend": minuend,
    "subtrahend": subtrahend,
    "n_cases": len(diff),
    "nonfinite": int((~np.isfinite(diff)).sum()),
    "minuend_mean": float(means[minuend]),
    "subtrahend_mean": float(means[subtrahend]),
    "mean": mean,
    "low": low,
    "high": high,
  }


def _arms_cover_cases(scores: pd.DataFrame) -> bool:
  """Whether every case holds every arm of its context length, once."""
  per_case = scores.groupby(CASE).size()
  arms = scores.groupby("context_length")["arm"].nunique()
  lengths = per_case.index.get_level_values("context_length")
  return bool((per_case.to_numpy() == arms.reindex(lengths).to_numpy()).all())


def _paired(
  scores: pd.DataFrame,
  metrics: tuple[str, ...],
  primary: str,
  references: tuple[str, ...] | None = None,
) -> list[tuple[object, ...]]:
  """``primary`` less each reference arm, every other arm by default.

  The arms are those of each context length: an arm one ``L`` lacks, as
  the one-direction vine at an ``L`` the pass has not reached, has no row
  there.
  """
  if (
    scores.duplicated([*CASE, "arm"]).any()
    or primary not in set(scores["arm"])
    or not _arms_cover_cases(scores)
  ):
    raise ValueError(
      f"The {primary} arm and all references must cover identical cases, "
      f"once each"
    )
  pairs: list[tuple[object, ...]] = []
  for length, cell in scores.groupby("context_length"):
    if primary not in set(cell["arm"]):
      continue
    for metric in metrics:
      wide = cell.pivot(
        index=["station", "issue"], columns="arm", values=metric
      )
      others = wide.columns.drop(primary) if references is None else references
      for reference in [r for r in others if r in wide.columns]:
        diff = wide[primary] - wide[reference]
        mean, low, high = date_block_interval(
          diff.index.get_level_values("station").to_numpy(),
          diff.index.get_level_values("issue").to_numpy(),
          diff.to_numpy(),
        )
        pairs.append(
          (length, metric, primary, reference, len(diff), mean, low, high)
        )
  return pairs


def _means(scores: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
  """Each score's mean per context length and arm, stations weighed alike."""
  by_station = scores.groupby(["context_length", "arm", "station"])[
    metrics
  ].mean()
  return cast(
    "pd.DataFrame", by_station.groupby(level=["context_length", "arm"]).mean()
  )


def summarize(
  log_scores: pd.DataFrame,
  draw_scores: pd.DataFrame,
  margins: pd.DataFrame,
  *,
  primary: str = "vine-mixture",
  rescored: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
  """Score means, paired date intervals and marginal calibration, per ``L``.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      One row per station, context length, test issue and arm, including
      ``primary``, with its ``joint_nll``.
  draw_scores : pandas.DataFrame
      One row per station, context length, scored issue and sampled arm,
      including ``primary``.
  margins : pandas.DataFrame
      One row per station, context length, test issue and measured variable.
  primary : str, default="vine-mixture"
      The arm every other arm is compared with, case by case.
  rescored : pandas.DataFrame, optional
      The scores read again from the stored draws
      (:func:`~npcc.experiments.application.rescore.rescore_cells`), whose
      :data:`CENTERED` column, of the draws as stored, joins the paired
      table.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``summary_scores``: each score's mean per context length and arm,
      every station weighted equally; the log score over every test issue,
      the draw scores over the scored ones, missing for an arm not drawn
      from. ``summary_paired``: per context length and score, ``primary``
      less ``reference`` with a date-block interval: the primary arm less
      each other arm. Rows added to the summary after the results at
      ``L = 365``, marked ``added_after_l365``, follow: :data:`CHAIN` less
      :data:`INDEPENDENCE` on the log score and :data:`CHAIN_PAIRED`,
      :data:`CHAIN` less :data:`CHAIN_MEMBER` on the log score, mirroring
      the vine mixture less its first member, and, with ``rescored``, the
      primary arm less each other and :data:`CHAIN` less
      :data:`INDEPENDENCE` on :data:`CENTERED`. The marker says when a row
      was added, not whether its comparison was planned. With
      ``rescored``, ``summary_scores`` also holds :data:`CENTERED` for the
      drawn arms, and ``added_after_l365_scores`` names it.
      ``summary_margins``: each variable's mean CRPS and log score and its
      PITs' uniformity, per context length.

  Raises
  ------
  ValueError
      If a case is repeated, or the arms or margins do not cover the same
      cases.
  """
  if margins.duplicated([*CASE, "variable"]).any():
    raise ValueError("Weather summaries must have unique case keys")
  expected = pd.MultiIndex.from_frame(log_scores[CASE].drop_duplicates())
  if (
    set(margins["variable"]) != set(MODELED)
    or len(margins) != len(expected) * len(MODELED)
    or not pd.MultiIndex.from_frame(margins[CASE]).difference(expected).empty
  ):
    raise ValueError(
      "Every scored case must have three matching marginal results"
    )
  if not (
    pd.MultiIndex.from_frame(draw_scores[CASE]).difference(expected).empty
  ):
    raise ValueError("Every drawn case must be a test issue")
  pairs = _paired(log_scores, ("joint_nll",), primary)
  pairs += _paired(draw_scores, DRAW_PAIRED, primary)
  added = _paired(log_scores, ("joint_nll",), CHAIN, (INDEPENDENCE,))
  added += _paired(draw_scores, CHAIN_PAIRED, CHAIN, (INDEPENDENCE,))
  added += _paired(log_scores, ("joint_nll",), CHAIN, (CHAIN_MEMBER,))
  own = pd.DataFrame()
  if rescored is not None and not rescored.empty:
    own = rescored[rescored["margins"] == "own"]
    added += _paired(own, (CENTERED,), primary)
    added += _paired(own, (CENTERED,), CHAIN, (INDEPENDENCE,))
  paired = pd.DataFrame(
    pairs + added,
    columns=[
      "context_length",
      "score",
      "primary",
      "reference",
      "n_cases",
      "primary_minus_reference",
      "low",
      "high",
    ],
  )
  paired["added_after_l365"] = [False] * len(pairs) + [True] * len(added)
  drawn = [
    c
    for c in draw_scores
    if c in DRAW_PAIRED or c.startswith(("crps_", "violation_"))
  ]
  means = _means(log_scores, ["joint_nll"]).join(
    _means(draw_scores, drawn), how="left"
  )
  if not own.empty:
    means = means.join(_means(own, [CENTERED]), how="left")
    means["added_after_l365_scores"] = CENTERED
  rows = []
  for key, group in margins.groupby(["context_length", "variable"]):
    length, variable = cast("tuple[int, str]", key)
    station_means = group.groupby("station")[["crps", "logpdf"]].mean()
    rows.append(
      {
        "context_length": length,
        "variable": variable,
        "crps": station_means["crps"].mean(),
        "nll": -station_means["logpdf"].mean(),
        "mean_pit": group["pit"].mean(),
        **uniformity(group["pit"].to_numpy()),
      }
    )
  return {
    "summary_scores": means.reset_index(),
    "summary_paired": paired,
    "summary_margins": pd.DataFrame(rows),
  }


#: The recalibrated independence copula, the arm :func:`summarize_recal`
#: pairs every other with.
RECAL = "recal"


def summarize_recal(log_scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
  """The log-score gains over the recalibrated independence copula.

  Each difference is paired within a case, station and test issue, as
  :func:`summarize` pairs the primary arm. Every arm but the independence
  copula is put first, ``arm - recal``, so that a negative difference is a
  gain over recal; the independence copula is put second, ``recal -
  independence``, the gain of recal over it.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      One row per station, context length, test issue and arm, with its
      ``joint_nll``; :data:`RECAL` among the arms.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``summary_paired_recal``: per context length, ``minuend``,
      ``subtrahend``, ``n_cases`` and the difference's mean with its
      date-block interval (:func:`date_block_interval`).
      ``summary_station_recal``: per station and context length, the same
      differences averaged over the station's test issues. Both are empty
      when no case holds :data:`RECAL`.

  Raises
  ------
  ValueError
      If a case is repeated, or the arms do not cover the same cases.
  """
  if RECAL not in set(log_scores["arm"]):
    return {
      "summary_paired_recal": pd.DataFrame(),
      "summary_station_recal": pd.DataFrame(),
    }
  if log_scores.duplicated([*CASE, "arm"]).any() or not _arms_cover_cases(
    log_scores
  ):
    raise ValueError(
      f"The {RECAL} arm and all others must cover identical cases, once each"
    )
  wide = log_scores.pivot_table(
    index=CASE, columns="arm", values="joint_nll", aggfunc="first"
  )
  pairs = [
    (arm, RECAL) if arm != "independence" else (RECAL, arm)
    for arm in wide.columns
    if arm != RECAL
  ]
  rows: list[dict[str, object]] = []
  station_parts: list[pd.DataFrame] = []
  for length, cell in wide.groupby(level="context_length"):
    stations = cell.index.get_level_values("station").to_numpy()
    issues = cell.index.get_level_values("issue").to_numpy()
    held = set(cell.columns[cell.notna().any()])
    for minuend, subtrahend in pairs:
      if not {minuend, subtrahend} <= held:
        continue
      diff = (cell[minuend] - cell[subtrahend]).to_numpy()
      mean, low, high = date_block_interval(stations, issues, diff)
      rows.append(
        {
          "context_length": length,
          "minuend": minuend,
          "subtrahend": subtrahend,
          "n_cases": len(diff),
          "mean": mean,
          "low": low,
          "high": high,
        }
      )
      per_station = (
        pd.Series(diff, index=pd.Index(stations, name="station"))
        .groupby(level="station")
        .mean()
      )
      station_parts.append(
        pd.DataFrame(
          {
            "station": per_station.index,
            "context_length": length,
            "minuend": minuend,
            "subtrahend": subtrahend,
            "diff": per_station.to_numpy(),
          }
        )
      )
  return {
    "summary_paired_recal": pd.DataFrame(rows),
    "summary_station_recal": pd.concat(station_parts, ignore_index=True),
  }


#: The table of :func:`summarize_unsaturated`.
UNSATURATED = "summary_added_after_l365_logscore_rh_lt100"
#: The columns of :data:`UNSATURATED` a pair fills, before ``mirrors``.
_UNSATURATED_COLUMNS = (
  "context_length",
  "score",
  "primary",
  "reference",
  "n_cases",
  "primary_minus_reference",
  "low",
  "high",
)


def _unsaturated_cases(
  log_scores: pd.DataFrame, humidity: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """``log_scores`` keyed by date, then without its saturated test days."""
  keyed = log_scores.assign(
    issue=pd.to_datetime(log_scores["issue"]).astype("datetime64[ns]")
  )
  days = humidity[[*CASE, "saturated"]].assign(
    issue=pd.to_datetime(humidity["issue"]).astype("datetime64[ns]")
  )
  merged = keyed.merge(days, on=CASE, how="left", validate="many_to_one")
  unread = merged["saturated"].isna()
  if unread.any():
    first = merged.loc[unread, CASE].iloc[0].to_dict()
    raise ValueError(
      f"humidity must hold every test issue of log_scores; got "
      f"{int(unread.sum())} rows without one, such as {first}"
    )
  kept = cast("pd.DataFrame", merged[~merged["saturated"].astype(bool)])
  return keyed, kept.drop(columns="saturated")


def summarize_unsaturated(
  log_scores: pd.DataFrame,
  humidity: pd.DataFrame,
  *,
  primary: str = "vine-mixture",
) -> dict[str, pd.DataFrame]:
  """The log score's paired differences without the saturated test days.

  The rows are those of the log score in :func:`summarize` and
  :func:`summarize_recal`, with the same date-block intervals, on the test
  days whose relative humidity, as the data publishes it, is below 100: a
  saturated day is the one case the series moves, to
  :data:`~npcc.experiments.application.series.HUMIDITY_CAP`, and the
  published humidity never exceeds 100.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      One row per station, context length, test issue and arm, with its
      ``joint_nll``.
  humidity : pandas.DataFrame
      One row per station, context length and test issue, with
      ``saturated``
      (:func:`~npcc.experiments.application.runner.humidity_on_test_days`).
  primary : str, default="vine-mixture"
      The arm every other arm is compared with, as in :func:`summarize`.

  Returns
  -------
  dict of str to pandas.DataFrame
      :data:`UNSATURATED`: per context length, ``primary`` less
      ``reference`` on ``joint_nll`` with ``n_cases``, the mean
      (``primary_minus_reference``) and its interval (``low``, ``high``),
      and ``n_cases_all``, the cases before the saturated days were left
      out. ``mirrors`` names the table each row repeats: ``paired``, the
      primary arm less every other and the chain mixture less independence
      and less its first member, or ``paired_recal``, each arm less
      :data:`RECAL` and :data:`RECAL` less independence. Every row has
      ``added_after_l365`` true. Empty when there are no log scores.

  Raises
  ------
  ValueError
      If a test issue of ``log_scores`` has no row in ``humidity``.
  """
  if log_scores.empty:
    return {UNSATURATED: pd.DataFrame()}
  keyed, kept = _unsaturated_cases(log_scores, humidity)
  pairs = _paired(kept, ("joint_nll",), primary)
  pairs += _paired(kept, ("joint_nll",), CHAIN, (INDEPENDENCE,))
  pairs += _paired(kept, ("joint_nll",), CHAIN, (CHAIN_MEMBER,))
  columns = list(_UNSATURATED_COLUMNS)
  paired = pd.DataFrame(pairs, columns=columns).assign(mirrors="paired")
  recal = summarize_recal(kept)["summary_paired_recal"]
  if not recal.empty:
    recal = recal.rename(
      columns={
        "minuend": "primary",
        "subtrahend": "reference",
        "mean": "primary_minus_reference",
      }
    ).assign(score="joint_nll", mirrors="paired_recal")
    paired = pd.concat(
      [paired, recal[[*columns, "mirrors"]]], ignore_index=True
    )
  cases = keyed.drop_duplicates(CASE).groupby("context_length").size()
  paired["n_cases_all"] = paired["context_length"].map(cases).astype(int)
  paired.insert(0, "added_after_l365", True)
  return {UNSATURATED: paired}


def unsaturated_pairs(
  log_scores: pd.DataFrame,
  humidity: pd.DataFrame,
  primaries: tuple[str, ...],
  references: tuple[str, ...],
  *,
  mirrors: str,
) -> pd.DataFrame:
  """Each primary arm less each reference without the saturated test days.

  The rows of :func:`summarize_unsaturated` for arms it does not pair, such
  as arms scored after the cells were collected: the same test days kept,
  the same pairing and the same date-block intervals. An arm one ``L``
  lacks has no row there.

  Parameters
  ----------
  log_scores : pandas.DataFrame
      One row per station, context length, test issue and arm, with its
      ``joint_nll``; every arm of a context length on every case of it.
  humidity : pandas.DataFrame
      One row per station, context length and test issue, with
      ``saturated``, as in :func:`summarize_unsaturated`.
  primaries : tuple of str
      The arms each difference starts from.
  references : tuple of str
      The arms taken from each primary.
  mirrors : str
      The table the rows repeat, written in ``mirrors``.

  Returns
  -------
  pandas.DataFrame
      :data:`UNSATURATED`'s columns: ``added_after_l365``, true, then per
      context length, primary and reference, ``n_cases``, the mean
      (``primary_minus_reference``) and its interval (``low``, ``high``),
      ``mirrors`` and ``n_cases_all``, the cases before the saturated days
      were left out. Empty, with those columns, when no pair is held.

  Raises
  ------
  ValueError
      If a test issue of ``log_scores`` has no row in ``humidity``, or the
      arms of a pair do not cover the same cases, once each.
  """
  columns = ["added_after_l365", *_UNSATURATED_COLUMNS, "mirrors"]
  if log_scores.empty:
    return pd.DataFrame(columns=[*columns, "n_cases_all"])
  keyed, kept = _unsaturated_cases(log_scores, humidity)
  held = set(kept["arm"])
  pairs: list[tuple[object, ...]] = []
  for primary in (p for p in primaries if p in held):
    arms = cast("pd.Series", kept["arm"]).isin([primary, *references])
    pairs += _paired(
      cast("pd.DataFrame", kept[arms]), ("joint_nll",), primary, references
    )
  paired = pd.DataFrame(pairs, columns=list(_UNSATURATED_COLUMNS)).assign(
    mirrors=mirrors
  )
  paired.insert(0, "added_after_l365", True)
  cases = keyed.drop_duplicates(CASE).groupby("context_length").size()
  paired["n_cases_all"] = paired["context_length"].map(cases).astype(int)
  return paired
