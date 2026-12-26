"""Scores read again from the draws a cell stored, with no fit and no draw.

Every sampled arm's draws are stored in ``draws.npz`` at the scored issues
(:mod:`npcc.experiments.application.runner`), in float32. From them, and the
station's observations and training rows, :func:`rescore_cells` scores
every case twice per arm:

- ``margins = "own"``: the draws as stored. Beside the energy and variogram
  scores of (T, RH, p) as the cell scored them, each variable divided by its
  training standard deviation, this gives the *centered* variogram score
  (``variogram_centered``), each variable less its training mean first, and
  the CRPS of T, RH and p from the draws
  (:func:`~npcc.experiments.scores.crps_sample`).
- ``margins = "independence"``: the same-margins diagnostic. Each mixture's
  draws keep their ranks and take the independence arm's values
  (:func:`same_margins`), so that every arm has the independence arm's
  margins and differs from it only in how the draws are paired; the dew
  point and the mixing ratio are derived again from the new triples. The
  independence arm is used as stored.

Each case also carries the three pairs' terms of the uncentered variogram
score (``variogram_T_RH``, ``variogram_T_p``, ``variogram_RH_p``), which
add up to it: what that score compares, beside the offsets between the
variables' training means in training standard deviations.

:func:`summarize_rescored` pairs the arms on both, with
:func:`~npcc.experiments.application.scores.date_block_interval`. Its
tables were added to A1's summary after the results at ``L = 365`` had
been read, and say so in their names and in a column.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from npcc.experiments.application.derived import derive
from npcc.experiments.application.forecast import SAMPLED
from npcc.experiments.application.runner import load_series
from npcc.experiments.application.scores import (
  CASE,
  CENTERED,
  INDEPENDENCE,
  VARIABLES,
  crps_column,
  date_block_interval,
)
from npcc.experiments.application.series import DERIVED, MODELED
from npcc.experiments.scores import crps_sample, energy_score, variogram_score

if TYPE_CHECKING:
  from collections.abc import Mapping, Sequence
  from pathlib import Path

  from npcc.experiments.application.config import ApplicationConfig
  from npcc.experiments.application.runner import Cell

__all__ = [
  "ADDED_MARKER",
  "ADDED_PAIRS",
  "STORED_TOLERANCE",
  "VARIOGRAM_PAIRS",
  "pair_column",
  "rescore_cells",
  "rescore_draws",
  "same_margins",
  "summarize_rescored",
  "triple_scores",
]

#: The column, and the table-name part, marking a summary added to A1 after
#: the results at ``L = 365`` were read.
ADDED_MARKER = "added_after_l365"
#: Every difference the added tables give, ``(minuend, subtrahend)``.
ADDED_PAIRS: tuple[tuple[str, str], ...] = (
  ("chain-mixture", INDEPENDENCE),
  ("vine-mixture", INDEPENDENCE),
  ("vine-mixture", "chain-mixture"),
)
#: How far a score rescored from the float32 draws may be from the one the
#: cell computed from its float64 draws: ``STORED_TOLERANCE * (1 + |s|)``
#: for a stored score ``s``. The storage moves a draw by about ``6e-8`` of
#: itself; this is a hundred times that, and far below any difference
#: between arms.
STORED_TOLERANCE = 1e-5
#: How far centering may move the energy score, which it leaves unchanged:
#: rounding of values near a hundred standard deviations.
_CENTERING_ATOL = 1e-9
#: The CRPS columns of the three measured variables.
_MEASURED_CRPS = tuple(crps_column(v) for v in MODELED)
#: The CRPS columns of the two derived variables.
_DERIVED_CRPS = tuple(crps_column(v) for v in DERIVED)
#: The scores of the same-margins diagnostic.
_SAME_MARGINS = ("energy", "variogram", CENTERED, *_DERIVED_CRPS)
#: The stored draw scores a rescored case is checked against.
_STORED = ("energy", "variogram", *_DERIVED_CRPS)
#: The pairs of (T, RH, p) a variogram score sums over: label, then the two
#: variables' columns.
VARIOGRAM_PAIRS: tuple[tuple[str, int, int], ...] = (
  ("T,RH", 0, 1),
  ("T,p", 0, 2),
  ("RH,p", 1, 2),
)
#: Each arm's short name in the variogram pairs' tables.
_SHORT = {"chain-mixture": "chain", "vine-mixture": "vine"}


def pair_column(label: str) -> str:
  """The column of a pair's variogram term, e.g. ``variogram_T_RH``.

  Parameters
  ----------
  label : str
      The pair's label in :data:`VARIOGRAM_PAIRS`, such as ``"T,RH"``.

  Returns
  -------
  str
      ``variogram_`` and the label, its comma an underscore.
  """
  return "variogram_" + label.replace(",", "_")


def same_margins(ranked: np.ndarray, margins: np.ndarray) -> np.ndarray:
  """The draws of ``ranked`` with the values of ``margins`` at their ranks.

  For each case and variable, the ``m`` draws of ``ranked`` are put in
  ascending order, ties by the draw's index (a stable sort), and the draw
  of rank ``r`` takes the ``r``-th smallest draw of ``margins``. The result
  has the margins of ``margins`` and the ranks of ``ranked``.

  Parameters
  ----------
  ranked : numpy.ndarray, shape (n, m, k)
      The draws whose ranks are kept.
  margins : numpy.ndarray, shape (n, m, k)
      The draws whose values are kept.

  Returns
  -------
  numpy.ndarray, shape (n, m, k)
      The re-ranked draws, of ``margins``' dtype.

  Raises
  ------
  ValueError
      If the shapes differ or a draw is not finite.
  """
  if ranked.shape != margins.shape or ranked.ndim != 3:
    raise ValueError(
      f"ranked and margins must be two arrays of one shape (n, m, k); got "
      f"{ranked.shape} and {margins.shape}"
    )
  if not (np.isfinite(ranked).all() and np.isfinite(margins).all()):
    raise ValueError("same_margins must be given finite draws; got nonfinite")
  order = np.argsort(ranked, axis=1, kind="stable")
  out = np.empty_like(margins)
  np.put_along_axis(out, order, np.sort(margins, axis=1), axis=1)
  return out


def triple_scores(
  triple: np.ndarray,
  observed: np.ndarray,
  mean: np.ndarray,
  scale: np.ndarray,
) -> dict[str, np.ndarray]:
  """Every rescored column of one arm's draws of (T, RH, p).

  Parameters
  ----------
  triple : numpy.ndarray, shape (n, m, 3)
      The draws of T, RH and p.
  observed : numpy.ndarray, shape (n, 5)
      The observations, in the order of
      :data:`~npcc.experiments.application.scores.VARIABLES`.
  mean, scale : numpy.ndarray, shape (3,)
      The training mean and standard deviation of T, RH and p.

  Returns
  -------
  dict of str to numpy.ndarray, shape (n,)
      The columns :func:`rescore_draws` describes.
  """
  measured = len(MODELED)
  y = observed[:, :measured]
  x, seen = triple / scale, y / scale
  xc, seen_c = (triple - mean) / scale, (y - mean) / scale
  table = {
    "energy": energy_score(x, seen),
    "energy_centered": energy_score(xc, seen_c),
    "variogram": variogram_score(x, seen),
    CENTERED: variogram_score(xc, seen_c),
  }
  for label, i, j in VARIOGRAM_PAIRS:
    table[pair_column(label)] = variogram_score(x[..., [i, j]], seen[:, [i, j]])
  # The CRPS does not depend on the order of the draws; sorted, two arms
  # holding the same values score bit-identically.
  for j, column in enumerate(_MEASURED_CRPS):
    table[column] = crps_sample(np.sort(triple[..., j], axis=1), y[:, j])
  derived = derive(triple, MODELED, DERIVED)
  for j, column in enumerate(_DERIVED_CRPS):
    table[column] = crps_sample(derived[..., j], observed[:, measured + j])
  return table


def rescore_draws(
  observed: np.ndarray,
  draws: Mapping[str, np.ndarray],
  mean: np.ndarray,
  scale: np.ndarray,
) -> pd.DataFrame:
  """Score one cell's stored draws, as stored and under the same margins.

  Parameters
  ----------
  observed : numpy.ndarray, shape (n, 5)
      The observations at the scored issues, in the order of
      :data:`~npcc.experiments.application.scores.VARIABLES`.
  draws : mapping of str to numpy.ndarray, shape (n, m, 5)
      Each sampled arm's draws, the independence arm among them; only the
      measured three variables are read, the derived two are derived again.
  mean, scale : numpy.ndarray, shape (3,)
      The training mean and standard deviation of T, RH and p.

  Returns
  -------
  pandas.DataFrame
      One row per ``margins`` (``"own"``, then ``"independence"``), arm and
      issue, in the order of ``observed``: ``energy`` and ``variogram`` of
      (T, RH, p), each divided by ``scale``; the same two centered
      (``energy_centered``, ``variogram_centered``), less ``mean`` first;
      each pair's term of ``variogram`` (:func:`pair_column`); and the CRPS
      of each measured and derived variable in its own unit.

  Raises
  ------
  ValueError
      If the shapes or scales are wrong, the independence arm is missing, or
      a score is not finite.
  """
  measured = len(MODELED)
  observed = np.asarray(observed, dtype=np.float64)
  n = observed.shape[0]
  if INDEPENDENCE not in draws:
    raise ValueError(
      f"draws must hold the {INDEPENDENCE} arm; got {sorted(draws)}"
    )
  shapes = {arm: values.shape for arm, values in draws.items()}
  if observed.shape != (n, len(VARIABLES)) or any(
    len(s) != 3 or s[0] != n or s[2] != len(VARIABLES) for s in shapes.values()
  ):
    raise ValueError(
      f"observed and every arm's draws must have shapes (n, 5) and "
      f"(n, m, 5); got {observed.shape} and {shapes}"
    )
  mean = np.asarray(mean, dtype=np.float64)
  scale = np.asarray(scale, dtype=np.float64)
  if (
    mean.shape != (measured,)
    or scale.shape != (measured,)
    or not np.isfinite(mean).all()
    or not (np.isfinite(scale) & (scale > 0)).all()
  ):
    raise ValueError(
      f"mean and scale must be three finite values, scale positive; got "
      f"{mean} and {scale}"
    )
  triples = {
    arm: np.asarray(values[..., :measured], dtype=np.float64)
    for arm, values in draws.items()
  }
  reference = triples[INDEPENDENCE]
  frames: list[pd.DataFrame] = []
  for margins in ("own", INDEPENDENCE):
    for arm, triple in triples.items():
      if margins == INDEPENDENCE and arm != INDEPENDENCE:
        triple = same_margins(triple, reference)
      frame = pd.DataFrame(triple_scores(triple, observed, mean, scale))
      frame.insert(0, "margins", margins)
      frame.insert(0, "arm", arm)
      frames.append(frame)
  out = pd.concat(frames, ignore_index=True)
  if not np.isfinite(out.drop(columns=["arm", "margins"]).to_numpy()).all():
    raise ValueError("Rescored weather scores must be finite; got nonfinite")
  return out


def rescore_cells(
  cfg: ApplicationConfig, cells_root: Path, cells: Sequence[Cell]
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Rescore the stored draws of every cell (:func:`rescore_draws`).

  Each cell's observations, training mean and training standard deviation
  are read from its station's series, the mean and the standard deviation
  over ``series.training_rows()``, the rows the cell's own scale was taken
  over, missing values skipped.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings the cells were computed under.
  cells_root : pathlib.Path
      The folder holding one folder per cell.
  cells : sequence of Cell
      The cells to read; no other cell is read.

  Returns
  -------
  rescored : pandas.DataFrame
      :func:`rescore_draws`'s rows with the case columns first.
  training : pandas.DataFrame
      One row per cell: ``station``, ``context_length``, and the training
      ``mean_<variable>`` and ``sd_<variable>`` of T, RH and p. Both are
      empty when no cell stored its draws.

  Raises
  ------
  ValueError
      If only some cells stored their draws, or a cell's draws do not match
      its series.
  """
  stored = [c for c in cells if (cells_root / c.key / "draws.npz").is_file()]
  if not stored:
    return pd.DataFrame(), pd.DataFrame()
  if len(stored) != len(cells):
    lacking = [c.key for c in cells if c not in stored]
    raise ValueError(
      f"every cell rescored must hold draws.npz; got {len(lacking)} without "
      f"it, such as {lacking[:3]}"
    )
  frames: list[pd.DataFrame] = []
  moments: list[dict[str, object]] = []
  measured = len(MODELED)
  for cell in cells:
    series = load_series(cfg, cell)
    with np.load(cells_root / cell.key / "draws.npz") as arrays:
      issue = arrays["issue"]
      variables = tuple(str(v) for v in arrays["variables"])
      draws = {arm: arrays[arm] for arm in SAMPLED}
    if variables != VARIABLES:
      raise ValueError(
        f"cell {cell.key}'s draws must hold {list(VARIABLES)}; got "
        f"{list(variables)}"
      )
    rows = np.searchsorted(series.issue, issue)
    if (rows >= len(series.issue)).any() or (series.issue[rows] != issue).any():
      raise ValueError(
        f"cell {cell.key}'s draws must be at issues of its series; got "
        "issues the series does not hold"
      )
    training = series.y[series.training_rows(), :measured]
    mean, scale = np.nanmean(training, axis=0), np.nanstd(training, axis=0)
    frame = rescore_draws(series.y[rows], draws, mean, scale)
    moments.append(
      {
        "station": cell.station,
        "context_length": cell.context_length,
        **{
          f"mean_{_name(v)}": float(m)
          for v, m in zip(MODELED, mean, strict=True)
        },
        **{
          f"sd_{_name(v)}": float(sd)
          for v, sd in zip(MODELED, scale, strict=True)
        },
      }
    )
    frame.insert(0, "issue", np.tile(issue, len(frame) // len(issue)))
    frame.insert(0, "context_length", cell.context_length)
    frame.insert(0, "station", cell.station)
    frames.append(frame)
  return pd.concat(frames, ignore_index=True), pd.DataFrame(moments)


def _name(variable: str) -> str:
  """A response's name without its ``obs:`` prefix."""
  return variable.removeprefix("obs:")


def _pair_rows(
  scores: pd.DataFrame, columns: Sequence[str]
) -> list[dict[str, object]]:
  """Every pair of :data:`ADDED_PAIRS` on every column, per ``L``."""
  rows: list[dict[str, object]] = []
  for length, cell in scores.groupby("context_length"):
    for column in columns:
      wide = cell.pivot(
        index=["station", "issue"], columns="arm", values=column
      )
      stations = wide.index.get_level_values("station").to_numpy()
      issues = wide.index.get_level_values("issue").to_numpy()
      means = wide.groupby(level="station").mean().mean()
      for minuend, subtrahend in ADDED_PAIRS:
        diff = (wide[minuend] - wide[subtrahend]).to_numpy()
        mean, low, high = date_block_interval(stations, issues, diff)
        rows.append(
          {
            ADDED_MARKER: True,
            "context_length": length,
            "score": column,
            "minuend": minuend,
            "subtrahend": subtrahend,
            "n_cases": len(diff),
            "minuend_mean": float(means[minuend]),
            "subtrahend_mean": float(means[subtrahend]),
            "mean": mean,
            "low": low,
            "high": high,
          }
        )
  return rows


def _max_abs(values: pd.Series) -> float:
  """The largest magnitude, ``0`` for no value."""
  values = values.dropna()
  return float(values.abs().max()) if len(values) else 0.0


def _margin_gaps(same: pd.DataFrame) -> pd.Series:
  """Per ``L``, the largest gap of a measured CRPS from independence's."""
  wide = same.set_index([*CASE, "arm"])[list(_MEASURED_CRPS)].unstack("arm")
  gaps = [
    (wide[column][arm] - wide[column][INDEPENDENCE]).abs()
    for column in _MEASURED_CRPS
    for arm in wide[column].columns
  ]
  worst = pd.concat(gaps, axis=1).max(axis=1)
  return cast("pd.Series", worst.groupby(level="context_length").max())


def _stored_checks(
  own: pd.DataFrame, draw_scores: pd.DataFrame
) -> list[dict[str, object]]:
  """Per ``L``: centering's change of the energy score, and the stored gaps."""
  keys = [*CASE, "arm"]
  # A CSV table reads its issues back as text.
  stored = draw_scores.assign(
    issue=pd.to_datetime(draw_scores["issue"]).astype("datetime64[ns]")
  )
  mine = own.assign(issue=pd.to_datetime(own["issue"]).astype("datetime64[ns]"))
  joined = mine.merge(
    stored[[*keys, *_STORED]],
    on=keys,
    how="left",
    suffixes=("", "_stored"),
    validate="one_to_one",
  )
  rows: list[dict[str, object]] = []
  for length, cell in joined.groupby("context_length"):
    row: dict[str, object] = {
      ADDED_MARKER: True,
      "context_length": length,
      "n_cases": len(cell.drop_duplicates(CASE)),
      "n_unmatched_stored": int(cell["energy_stored"].isna().sum()),
      "energy_centering_max_abs_diff": _max_abs(
        cell["energy_centered"] - cell["energy"]
      ),
    }
    for column in _STORED:
      stored_value = cell[f"{column}_stored"]
      gap = (cell[column] - stored_value).abs()
      row[f"{column}_stored_max_abs_diff"] = _max_abs(gap)
      row[f"{column}_stored_max_excess"] = _max_abs(
        (gap - STORED_TOLERANCE * (1.0 + stored_value.abs())).clip(lower=0.0)
      )
    rows.append(row)
  return rows


def _variogram_pairs(
  own: pd.DataFrame, training: pd.DataFrame, draw_scores: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
  """The pairs' parts of the uncentered variogram score, per station."""
  parts = [pair_column(label) for label, _, _ in VARIOGRAM_PAIRS]
  by_station = own.groupby(["context_length", "station", "arm"])[
    [*parts, "variogram"]
  ].mean()
  stored = draw_scores.groupby(["context_length", "station", "arm"])[
    "variogram"
  ].mean()
  total = by_station[parts].sum(axis=1)
  gap = (total - stored.reindex(total.index)).abs()
  if (
    gap.isna().any()
    or (
      gap > STORED_TOLERANCE * (1.0 + stored.reindex(total.index).abs())
    ).any()
  ):
    raise ValueError(
      f"the pairs' parts of the variogram score must add up to the stored "
      f"score for every station and arm, within {STORED_TOLERANCE} * (1 + "
      f"|stored|); got a gap of {gap.max()}"
    )
  moments = training.set_index(["context_length", "station"])
  names = [_name(v) for v in MODELED]
  rows: list[dict[str, object]] = []
  for (length, station), cell in by_station.groupby(
    level=["context_length", "station"]
  ):
    m = moments.loc[(length, station)]
    z = [float(m[f"mean_{n}"]) / float(m[f"sd_{n}"]) for n in names]
    arms = cell.droplevel(["context_length", "station"])
    for label, i, j in VARIOGRAM_PAIRS:
      rows.append(
        {
          ADDED_MARKER: True,
          "context_length": length,
          "station": station,
          "pair": label,
          "distance": abs(z[i] - z[j]),
          **{
            f"part_{_SHORT.get(str(arm), str(arm))}": float(
              arms.loc[arm, pair_column(label)]
            )
            for arm in arms.index
          },
        }
      )
  pairs = pd.DataFrame(rows)
  whole = (
    by_station["variogram"].groupby(level=["context_length", "arm"]).mean()
  )
  shares: list[dict[str, object]] = []
  for key, group in pairs.groupby(["context_length", "pair"]):
    length, label = cast("tuple[int, str]", key)
    row: dict[str, object] = {
      ADDED_MARKER: True,
      "context_length": length,
      "pair": label,
      "stations": len(group),
      "distance_mean": float(group["distance"].mean()),
      "distance_min": float(group["distance"].min()),
      "distance_max": float(group["distance"].max()),
    }
    for arm in whole.loc[length].index:
      short = _SHORT.get(str(arm), str(arm))
      part = float(group[f"part_{short}"].mean())
      row[f"part_{short}"] = part
      row[f"share_{short}"] = part / float(whole.loc[(length, arm)])
    shares.append(row)
  worst = cast("pd.Series", gap.groupby(level="context_length").max())
  return pairs, pd.DataFrame(shares), worst


def _station_scores(own: pd.DataFrame) -> pd.DataFrame:
  """Each station's mean centered variogram score, per ``L`` and arm."""
  means = cast(
    "pd.DataFrame",
    own.groupby(["station", "context_length", "arm"])[CENTERED]
    .mean()
    .rename("value")
    .reset_index(),
  )
  means.insert(3, "score", CENTERED)
  means.insert(0, ADDED_MARKER, True)
  return means


def summarize_rescored(
  rescored: pd.DataFrame, training: pd.DataFrame, draw_scores: pd.DataFrame
) -> dict[str, pd.DataFrame]:
  """The tables added to A1's summary after the results at ``L = 365``.

  Every difference is ``minuend - subtrahend`` over :data:`ADDED_PAIRS`,
  paired within a case, with its date-block interval
  (:func:`~npcc.experiments.application.scores.date_block_interval` at its
  defaults), and the equal-station mean of each side.

  Three checks are built in, and each refuses the summary when it fails:
  the CRPS of T, RH and p must be identical for every arm under the same
  margins; centering must leave the energy score unchanged up to rounding;
  every rescored case's energy score, variogram score and derived CRPS
  must match the score the cell stored, within the float32 storage's
  rounding (:data:`STORED_TOLERANCE`); and the pairs' parts of the
  variogram score, averaged over a station's scored days, must add up to
  its stored score, for every station and arm, within the same tolerance.

  Parameters
  ----------
  rescored, training : pandas.DataFrame
      :func:`rescore_cells`'s two tables.
  draw_scores : pandas.DataFrame
      The cells' stored draw scores, which the rescored ones are checked
      against.

  Returns
  -------
  dict of str to pandas.DataFrame
      ``summary_added_after_l365_crps_margins``: the CRPS of T, RH and p
      from the draws as stored. ``summary_added_after_l365_same_margins``:
      the energy score, both variogram scores and the CRPS of the derived
      variables under the same margins, with ``margins_crps_max_abs_diff``,
      the largest difference of a measured variable's CRPS between an arm
      and independence, zero by the check.
      ``summary_added_after_l365_checks``: per ``L``, the cases, the
      largest change of the energy score under centering, and each stored
      score's largest gap and its largest excess over the tolerance, zero
      by the check, and the largest gap between a station's summed pair
      parts and its stored variogram score.
      ``summary_added_after_l365_variogram_pairs``: per ``L``, station and
      pair of (T, RH, p), the ``distance`` ``|m_i / s_i - m_j / s_j|``
      between the training means in training standard deviations, and each
      arm's ``part_<arm>``, the pair's term of the uncentered variogram
      score averaged over the scored days.
      ``summary_added_after_l365_variogram_shares``: per ``L`` and pair, the
      distance's mean, minimum and maximum over stations, and each arm's
      mean part and its ``share_<arm>``, the mean part over the mean whole
      score, means over stations.
      ``summary_added_after_l365_station_scores``: per ``L``, arm and
      station, the mean of ``variogram_centered`` over the scored days, in
      the long layout of ``npcc-summary a1``'s station means (``score``,
      ``value``), so that Table A1-a gets its levels. Empty when
      ``rescored`` is.

  Raises
  ------
  ValueError
      If a case is repeated or lacks an arm, or a built-in check fails.
  """
  if rescored.empty:
    return {}
  arms = frozenset(a for pair in ADDED_PAIRS for a in pair)
  held = rescored.groupby([*CASE, "margins"])["arm"].agg(frozenset)
  if rescored.duplicated([*CASE, "arm", "margins"]).any() or not all(
    a == arms for a in held
  ):
    raise ValueError(
      f"rescored draws must hold each of {sorted(arms)} once per case and "
      f"margins; got repeated or missing arms"
    )
  own = rescored[rescored["margins"] == "own"]
  same = rescored[rescored["margins"] == INDEPENDENCE]
  margin_gaps = _margin_gaps(same)
  if (margin_gaps != 0.0).any():
    raise ValueError(
      f"the CRPS of T, RH and p must be identical for every arm under the "
      f"same margins; got differences up to {margin_gaps.max()}"
    )
  checks = pd.DataFrame(_stored_checks(own, draw_scores))
  centering = float(checks["energy_centering_max_abs_diff"].max())
  if centering > _CENTERING_ATOL:
    raise ValueError(
      f"the energy score must not change under centering; got a change of "
      f"{centering}"
    )
  unmatched = int(checks["n_unmatched_stored"].sum())
  excess = checks[[f"{c}_stored_max_excess" for c in _STORED]].max()
  if unmatched or (excess > 0.0).any():
    raise ValueError(
      f"every rescored score must match the stored one within "
      f"{STORED_TOLERANCE} * (1 + |stored|); got {unmatched} cases without "
      f"a stored score and excesses {excess.to_dict()}"
    )
  pairs, shares, parts_gap = _variogram_pairs(own, training, draw_scores)
  checks["variogram_parts_stored_max_abs_diff"] = (
    checks["context_length"].map(parts_gap).astype(float)
  )
  same_table = pd.DataFrame(_pair_rows(same, _SAME_MARGINS))
  same_table["margins_crps_max_abs_diff"] = (
    same_table["context_length"].map(margin_gaps).astype(float)
  )
  return {
    "summary_added_after_l365_crps_margins": pd.DataFrame(
      _pair_rows(own, _MEASURED_CRPS)
    ),
    "summary_added_after_l365_same_margins": same_table,
    "summary_added_after_l365_checks": checks,
    "summary_added_after_l365_variogram_pairs": pairs,
    "summary_added_after_l365_variogram_shares": shares,
    "summary_added_after_l365_station_scores": _station_scores(own),
  }
