"""Compare the dependence predicted for each day with the observed one.

A copula given the forecast of the day predicts another Kendall's tau every
day. The log score cannot tell whether the observations follow it, since an
estimated copula also changes the margins; Kendall's tau does not depend on
the margins of the draws. This script reads the draws and the observations'
corrected PITs that the corrected application stored, and compares the two::

    python scripts/paper/tau_reliability.py --cells RUN/cells --out OUT

**Fifths.** The scored days of a station are ordered by their predicted tau
and split into five groups. The predicted tau of a group is the mean of its
days' taus, the observed one the tau of the PITs over the group's days within
the station; both are then averaged over the stations. Every station has the
same share of its days in each group, so that differences between stations do
not enter: under a copula that is the same on all days, the observed tau is
the same in every group.

**Noise of the draws.** A day's tau comes from 100 draws, and days with a low
estimate would come out too low on average in the group they select. One half
of the draws therefore selects the groups and the other half gives the
predicted tau; both ways round are averaged.

**Intervals.** They come from the bootstrap of the application's scores
(:func:`npcc.experiments.application.scores.date_block_interval`): the dates
are resampled in blocks, for all stations at once, and then the stations. The
groups are those of the original sample. A date drawn twice does not make a
pair with itself.

The output folder gets three tables, one row per context length, estimator
and pair: ``fifths.csv`` (per group), ``change.csv`` (last less first group)
and ``spread.csv``. The latter splits the variance of the predicted tau within
a station into that of its months and that of the days of a month, both freed
of the noise of the draws by the covariance of the two halves' taus; a
constant copula has its mean tau alone.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from npcc.experiments.application.scores import date_block_counts

#: The estimators whose copula changes with the day, by their stored names.
ARMS = ("chain", "vine-orders")

#: The copulas that are the same on all days.
CONSTANT_ARMS = ("constant-vine", "constant-gaussian")

#: Groups of days per station.
GROUPS = 5

#: Replicates and seed of the bootstrap, those of the application's scores.
N_BOOT, SEED = 500, 2026


@dataclass(frozen=True)
class Station:
  """One station at one context length.

  Attributes
  ----------
  name : str
      The cell's folder name.
  issue : numpy.ndarray of datetime64, shape (n_days,)
      The scored days.
  halves : dict of str to numpy.ndarray, shape (2, n_pairs, n_days)
      Each estimator's tau of every pair and day, from the draws with an even
      and from those with an odd index.
  pits : numpy.ndarray, shape (n_days, n_variables)
      The observations' corrected PITs on these days.
  """

  name: str
  issue: np.ndarray
  halves: dict[str, np.ndarray]
  pits: np.ndarray


def concordance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Sign of concordance of every two points, over the last axis."""
  return np.sign(a[..., :, None] - a[..., None, :]) * np.sign(
    b[..., :, None] - b[..., None, :]
  )


def tau(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Kendall's tau over the last axis, for values without ties."""
  n = a.shape[-1]
  return concordance(a, b).sum(axis=(-2, -1)) / (n * (n - 1))


def variable_pairs(d: int) -> list[tuple[int, int]]:
  """The pairs of ``d`` variables, in order."""
  return [(i, j) for i in range(d) for j in range(i + 1, d)]


def read_station(cell: Path, arms: Sequence[str]) -> tuple[Station, list[str]]:
  """One station's taus and PITs, and the names of its variables."""
  with np.load(cell / "draws.npz", allow_pickle=False) as stored:
    names = [str(v) for v in stored["pit_variables"]]
    draws = {arm: np.asarray(stored[arm], dtype=float) for arm in arms}
    v_test, test_issue = stored["v_test"], stored["test_issue"]
  scored = pd.read_csv(cell / "draw_scores.csv", usecols=["issue"])
  issue = pd.to_datetime(scored["issue"].drop_duplicates()).to_numpy()
  issue = issue.astype("datetime64[ns]")
  days = {len(x) for x in draws.values()}
  if days != {len(issue)}:
    raise ValueError(
      f"{cell.name} must hold draws of its {len(issue)} scored days; got "
      f"{sorted(days)}"
    )
  row = {t: i for i, t in enumerate(test_issue.astype("datetime64[ns]"))}
  pits = v_test[[row[t] for t in issue]]
  halves = {
    arm: np.stack(
      [
        np.stack(
          [tau(x[:, h::2, i], x[:, h::2, j]) for i, j in variable_pairs(3)]
        )
        for h in (0, 1)
      ]
    )
    for arm, x in draws.items()
  }
  return Station(cell.name, issue, halves, pits), names


def groups_by_rank(values: np.ndarray, groups: int = GROUPS) -> np.ndarray:
  """The group of each value, lowest first, in sizes that differ by one."""
  rank = np.empty(len(values), dtype=int)
  rank[np.argsort(values, kind="stable")] = np.arange(len(values))
  return rank * groups // len(values)


def reliability(
  stations: Sequence[Station],
  arm: str,
  pair: int,
  *,
  groups: int = GROUPS,
  n_boot: int = N_BOOT,
  seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, float]]:
  """Predicted and observed tau per group of days, and their change.

  Parameters
  ----------
  stations : sequence of Station
      The stations.
  arm : str
      The estimator.
  pair : int
      The pair's index in :func:`variable_pairs`.
  groups : int, default=5
      Groups of days per station.
  n_boot, seed : int
      The bootstrap's replicates and seed.

  Returns
  -------
  table : pandas.DataFrame
      One row per group: ``group``, ``predicted``, ``observed``, ``low`` and
      ``high``.
  change : dict of str to float
      The last less the first group's ``predicted`` and ``observed`` tau,
      with the ``low`` and ``high`` ends of the latter's interval.
  """
  i, j = variable_pairs(3)[pair]
  dates = np.unique(np.concatenate([s.issue for s in stations]))
  rng = np.random.default_rng(seed)
  counts = date_block_counts(len(dates), n_boot=n_boot, rng=rng)
  picks = rng.integers(len(stations), size=(n_boot, len(stations)))
  drawn = np.zeros((n_boot, len(stations)))
  np.add.at(drawn, (np.arange(n_boot)[:, None], picks), 1.0)

  shape = (2, groups, len(stations))
  predicted, observed = np.empty(shape), np.empty(shape)
  replicate = np.empty((n_boot, *shape))
  for s, station in enumerate(stations):
    signs = concordance(station.pits[:, i], station.pits[:, j])
    weight = counts[:, np.searchsorted(dates, station.issue)]
    halves = station.halves[arm][:, pair]
    for h in (0, 1):
      group = groups_by_rank(halves[h], groups)
      for g in range(groups):
        days = np.flatnonzero(group == g)
        within, w = signs[np.ix_(days, days)], weight[:, days]
        predicted[h, g, s] = halves[1 - h][days].mean()
        observed[h, g, s] = within.sum() / (len(days) * (len(days) - 1))
        pairs_drawn = w.sum(axis=1) ** 2 - (w**2).sum(axis=1)
        replicate[:, h, g, s] = np.divide(
          ((w @ within) * w).sum(axis=1),
          pairs_drawn,
          out=np.full(n_boot, np.nan),
          where=pairs_drawn > 0,
        )
  # A station with fewer than two dates of a group drawn is left out of it.
  kept = drawn[:, None, None, :] * np.isfinite(replicate)
  total = (np.nan_to_num(replicate) * kept).sum(axis=-1)
  boot = (total / kept.sum(axis=-1)).mean(axis=1)
  low, high = np.quantile(boot, [0.025, 0.975], axis=0)
  table = pd.DataFrame(
    {
      "group": np.arange(1, groups + 1),
      "predicted": predicted.mean(axis=(0, 2)),
      "observed": observed.mean(axis=(0, 2)),
      "low": low,
      "high": high,
    }
  )
  ends = np.quantile(boot[:, -1] - boot[:, 0], [0.025, 0.975])
  first, last = table.iloc[0], table.iloc[-1]
  change = {
    "predicted": float(last["predicted"] - first["predicted"]),
    "observed": float(last["observed"] - first["observed"]),
    "low": float(ends[0]),
    "high": float(ends[1]),
  }
  return table, change


def spread(
  stations: Sequence[Station], arm: str, pair: int
) -> dict[str, float]:
  """Mean of the predicted tau, and its variation within a station.

  The variance over the days of a station is split into the variance between
  its months and that between the days of a month (one-way random effects).
  Products of the two halves' taus take the place of squares, so that the
  noise of the draws, which is independent between the halves, drops out.

  Returns
  -------
  dict of str to float
      ``tau``, the mean over days and stations; ``sd_within``, the standard
      deviation within a station; ``share_month``, the part of its square
      that lies between the months.
  """
  means, between, inside = [], [], []
  for station in stations:
    first, second = station.halves[arm][:, pair]
    means.append((first.mean() + second.mean()) / 2)
    month = station.issue.astype("datetime64[M]")
    labels, code, size = np.unique(
      month, return_inverse=True, return_counts=True
    )
    m1 = np.bincount(code, first) / size
    m2 = np.bincount(code, second) / size
    days = ((first - m1[code]) * (second - m2[code])).sum()
    days /= len(first) - len(labels)
    months = ((m1 - m1.mean()) * (m2 - m2.mean())).sum() / (len(labels) - 1)
    inside.append(days)
    between.append(months - days * (1 / size).mean())
  day, month_ = float(np.mean(inside)), float(np.mean(between))
  total = day + month_
  return {
    "tau": float(np.mean(means)),
    "sd_within": float(np.sqrt(max(total, 0.0))),
    "share_month": month_ / total if total > 0 else float("nan"),
  }


def main(argv: list[str] | None = None) -> int:
  """Read a run's cells and write the three tables."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--cells", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--context-length", type=int, nargs="+", default=[730, 365]
  )
  parser.add_argument("--workers", type=int, default=1)
  args = parser.parse_args(argv)
  read = partial(read_station, arms=(*ARMS, *CONSTANT_ARMS))
  rows: dict[str, list[pd.DataFrame]] = {"fifths": []}
  changes, spreads = [], []
  for length in args.context_length:
    cells = [
      c
      for c in sorted(args.cells.iterdir())
      if re.fullmatch(rf"s\d+_L{length}", c.name) and (c / "DONE").exists()
    ]
    if not cells:
      raise SystemExit(f"no finished station at L = {length} in {args.cells}")
    if args.workers > 1:
      with ProcessPoolExecutor(args.workers) as pool:
        loaded = list(pool.map(read, cells, chunksize=4))
    else:
      loaded = [read(c) for c in cells]
    stations = [s for s, _ in loaded]
    names = loaded[0][1]
    if any(n != names for _, n in loaded):
      raise SystemExit("every station must have the same variables")
    for p, (i, j) in enumerate(variable_pairs(3)):
      for arm in (*ARMS, *CONSTANT_ARMS):
        key = {
          "context_length": length,
          "estimator": arm,
          "pair": f"{names[i]}-{names[j]}",
        }
        sizes = {
          "stations": len(stations),
          "days": sum(len(s.issue) for s in stations),
        }
        varies = spread(stations, arm, p)
        if arm in CONSTANT_ARMS:
          varies = {"tau": varies["tau"]}
        spreads.append({**key, **varies, **sizes})
        if arm in ARMS:
          table, change = reliability(stations, arm, p)
          for at, (name, value) in enumerate(key.items()):
            table.insert(at, name, value)
          rows["fifths"].append(table)
          changes.append({**key, **change, **sizes})
  args.out.mkdir(parents=True, exist_ok=True)
  for name, frame in (
    ("fifths", pd.concat(rows["fifths"], ignore_index=True)),
    ("change", pd.DataFrame(changes)),
    ("spread", pd.DataFrame(spreads)),
  ):
    frame.to_csv(args.out / f"{name}.csv", index=False)
    print(f"{name}\n{frame.round(4).to_string(index=False)}\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
