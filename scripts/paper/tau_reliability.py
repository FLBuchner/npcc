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
pair with itself. ``--n-boot``, ``--seed`` and ``--block`` set the replicates,
the seed and the length of a block in dates; by default those of the
application's scores, with blocks of ``round(n_dates ** (1 / 3))`` dates. They
reach every interval, those of ``checks.csv`` included; the seed is also that
of the simulations of the last two checks.

**Days.** By default every day that a cell scores enters. ``--every N`` keeps,
per station, only the scored days a multiple of ``N`` days after the station's
first scored day, and drops the others before anything is computed; a cell
drawn on every day, read with ``--every 7``, gives the days of a cell drawn on
every seventh. ``--between START END`` keeps only the scored days from
``START`` to ``END``, both included, first; ``--every`` then counts from a
station's first day kept.

**Sealed year.** Every day from 2022-01-01 on is refused unless the
environment variable ``NPCC_A1_2022_GO`` is ``reading-plan-committed``: the
stored test days and scored days of every cell are checked before anything
else is read, and so are the days of the observations.

The output folder gets four tables, by context length, estimator and pair:
``fifths.csv`` (per group), ``change.csv`` (last less first group),
``spread.csv`` and ``checks.csv``. The third splits the variance of the
predicted tau within a station into that of its months and that of the days
of a month, both freed of the noise of the draws by the covariance of the two
halves' taus; a constant copula has its mean tau alone.

**Checks.** ``checks.csv`` holds the change between the last and the first
fifth under variations of the comparison:

- ``within months``: the days are ordered by the deviation of their predicted
  tau from the mean of the station's days of that month, so that the season
  does not enter.
- ``own margins``: the PITs of the observations are those under the
  estimator's own margins, which it has corrected given the covariates, i.e.
  the share of its draws below the observation. This needs the observations,
  hence the application's settings (``--config``) and data (``--data-dir``).
- ``constant copula``: the observations are replaced by draws from the
  estimator's margins of the day with the constant vine's copula. The change
  should be zero.
- ``own copula``: they are replaced by draws from the estimator. The change
  should be the predicted one.

The last two are means over simulations, with their Monte Carlo standard
error. A simulated observation comes from the half of the draws that did not
order the days, on the scale of the corrected PITs: the share of the day's
draws under independence below it. That share is itself an estimate, from 100
draws, which pulls the tau of the simulated days slightly towards zero.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from npcc.experiments.application.config import (
  ApplicationConfig,
  load_config,
)
from npcc.experiments.application.runner import Cell, load_series
from npcc.experiments.application.scores import date_block_counts

#: The estimators whose copula changes with the day, by their stored names.
ARMS = ("chain", "vine-orders")

#: The copulas that are the same on all days.
CONSTANT_ARMS = ("constant-vine", "constant-gaussian")

#: The draws whose margins are the corrected ones of every day.
REFERENCE = "independence"

#: Groups of days per station.
GROUPS = 5

#: Replicates and seed of the bootstrap, those of the application's scores.
N_BOOT, SEED = 10_000, 2026

#: Simulations behind each of the last two checks.
N_SIM = 200

#: The first sealed day, and the variable and value that open the days from it
#: on; those of ``npcc.experiments.application.seal`` (#173).
SEALED_FROM = np.datetime64("2022-01-01")
GO_VARIABLE = "NPCC_A1_2022_GO"
GO_VALUE = "reading-plan-committed"


@dataclass(frozen=True)
class Bootstrap:
  """The settings of the bootstrap behind every interval.

  Attributes
  ----------
  n_boot : int
      Replicates.
  seed : int
      Seed of the replicates.
  block : int or None
      Dates per block; ``None`` for the rule of the application's scores,
      ``round(n_dates ** (1 / 3))``.
  """

  n_boot: int = N_BOOT
  seed: int = SEED
  block: int | None = None

  def counts(self, n_dates: int, rng: np.random.Generator) -> np.ndarray:
    """How often each date is drawn, per replicate.

    Parameters
    ----------
    n_dates : int
        The number of distinct dates.
    rng : numpy.random.Generator
        The source of the block starts.

    Returns
    -------
    numpy.ndarray, shape (n_boot, n_dates)
        Each replicate's count of each date.
    """
    if self.block is None:
      return date_block_counts(n_dates, n_boot=self.n_boot, rng=rng)
    # The circular block bootstrap of date_block_counts, with a given length.
    if self.block < 1 or self.n_boot < 1:
      raise ValueError(
        f"block and n_boot must be positive; got {self.block} and {self.n_boot}"
      )
    n_blocks = -(-n_dates // self.block)
    starts = rng.integers(n_dates, size=(self.n_boot, n_blocks))
    drawn = (starts[..., None] + np.arange(self.block)) % n_dates
    drawn = drawn.reshape(self.n_boot, -1)[:, :n_dates]
    counts = np.zeros((self.n_boot, n_dates))
    np.add.at(counts, (np.arange(self.n_boot)[:, None], drawn), 1.0)
    return counts


#: The bootstrap of the application's scores.
BOOTSTRAP = Bootstrap()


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
  simulated : dict of str to dict of str to numpy.ndarray
      For the ``constant copula`` and the ``own copula``, each estimator's
      draws on the scale of ``pits``, of shape (n_days, n_draws,
      n_variables).
  own : dict of str to numpy.ndarray, shape (n_days, n_variables)
      The observations' PITs under each estimator's own margins; empty
      without the observations.
  """

  name: str
  issue: np.ndarray
  halves: dict[str, np.ndarray]
  pits: np.ndarray
  simulated: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
  own: dict[str, np.ndarray] = field(default_factory=dict)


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


def share_below(draws: np.ndarray, values: np.ndarray) -> np.ndarray:
  """Share of a day's draws below each value, half of the ties counted.

  Parameters
  ----------
  draws : numpy.ndarray, shape (n_days, n_draws, n_variables)
      The draws.
  values : numpy.ndarray, shape (n_days, n_values, n_variables)
      The values.

  Returns
  -------
  numpy.ndarray, shape (n_days, n_values, n_variables)
      The shares.
  """
  at, below = values[:, :, None], draws[:, None]
  return ((below < at) + 0.5 * (below == at)).mean(axis=2)


def with_ranks_of(values: np.ndarray, ranked: np.ndarray) -> np.ndarray:
  """The draws ``values`` of every day, put in the order of ``ranked``'s."""
  rank = np.argsort(np.argsort(ranked, axis=1, kind="stable"), axis=1)
  return np.take_along_axis(np.sort(values, axis=1), rank, axis=1)


def check_open(days: np.ndarray, where: str) -> None:
  """Refuse days from :data:`SEALED_FROM` on, unless they are opened.

  Parameters
  ----------
  days : numpy.ndarray of datetime64
      The days.
  where : str
      What holds them, for the message.

  Raises
  ------
  ValueError
      If a day is sealed and :data:`GO_VARIABLE` is not :data:`GO_VALUE`.
  """
  if os.environ.get(GO_VARIABLE) == GO_VALUE:
    return
  sealed = int((np.asarray(days).astype("datetime64[D]") >= SEALED_FROM).sum())
  if sealed:
    raise ValueError(
      f"{where} must hold no day from {SEALED_FROM} on unless {GO_VARIABLE} "
      f"is {GO_VALUE!r}; got {sealed} such days"
    )


def check_cell(cell: Path) -> None:
  """Refuse a cell whose stored test days or scored days are sealed."""
  with np.load(cell / "draws.npz", allow_pickle=False) as stored:
    check_open(stored["test_issue"], f"{cell.name}/draws.npz")
  scored = pd.read_csv(cell / "draw_scores.csv", usecols=["issue"])
  check_open(
    pd.to_datetime(scored["issue"]).to_numpy(), f"{cell.name}/draw_scores.csv"
  )


def observations(
  cfg: ApplicationConfig, cell: str, issue: np.ndarray, d: int
) -> np.ndarray:
  """The first ``d`` responses of a cell's station on the days ``issue``."""
  match = re.fullmatch(r"s(\d+)_L(\d+)", cell)
  if match is None:
    raise ValueError(f"a cell must be named like s000_L730; got {cell}")
  check_open(issue, f"the observations of {cell}")
  series = load_series(cfg, Cell(int(match[1]), int(match[2])))
  row = {t: i for i, t in enumerate(series.issue.astype("datetime64[ns]"))}
  return series.y[[row[t] for t in issue], :d]


def every_nth(issue: np.ndarray, every: int | None) -> np.ndarray:
  """Which days lie a multiple of ``every`` days after the first; all if None.

  Parameters
  ----------
  issue : numpy.ndarray of datetime64, shape (n_days,)
      The days.
  every : int or None
      The distance in days between two days kept.

  Returns
  -------
  numpy.ndarray of bool, shape (n_days,)
      Whether each day is kept.
  """
  if every is None:
    return np.ones(len(issue), dtype=bool)
  if every < 1:
    raise ValueError(f"every must be a positive number of days; got {every}")
  after = (issue - issue.min()) // np.timedelta64(1, "D")
  return after % every == 0


def within(
  issue: np.ndarray, between: tuple[np.datetime64, np.datetime64] | None
) -> np.ndarray:
  """Which days lie from the first to the last day of ``between``; all if None.

  Parameters
  ----------
  issue : numpy.ndarray of datetime64, shape (n_days,)
      The days.
  between : tuple of numpy.datetime64, or None
      The first and the last day kept.

  Returns
  -------
  numpy.ndarray of bool, shape (n_days,)
      Whether each day is kept.
  """
  if between is None:
    return np.ones(len(issue), dtype=bool)
  day = issue.astype("datetime64[D]")
  return (day >= between[0]) & (day <= between[1])


def read_station(
  cell: Path,
  cfg: ApplicationConfig | None = None,
  every: int | None = None,
  between: tuple[np.datetime64, np.datetime64] | None = None,
) -> tuple[Station, list[str]]:
  """One station's taus and PITs, and the names of its variables.

  ``between`` keeps only the scored days in that window (:func:`within`), and
  ``every`` then only those a multiple of that many days after the first day
  kept (:func:`every_nth`).
  """
  check_cell(cell)
  arms = (*ARMS, *CONSTANT_ARMS)
  with np.load(cell / "draws.npz", allow_pickle=False) as stored:
    names = [str(v) for v in stored["pit_variables"]]
    draws = {arm: np.asarray(stored[arm], dtype=float) for arm in arms}
    reference = np.asarray(stored[REFERENCE], dtype=float)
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
  keep = within(issue, between)
  if between is not None and not keep.any():
    raise ValueError(
      f"{cell.name} must have scored days from {between[0]} to {between[1]}; "
      "got none"
    )
  keep[keep] = every_nth(issue[keep], every)
  issue, reference = issue[keep], reference[keep]
  draws = {arm: x[keep] for arm, x in draws.items()}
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
  constant = draws[CONSTANT_ARMS[0]]
  simulated = {
    "constant copula": {
      arm: share_below(reference, with_ranks_of(draws[arm], constant))
      for arm in ARMS
    },
    "own copula": {arm: share_below(reference, draws[arm]) for arm in ARMS},
  }
  own: dict[str, np.ndarray] = {}
  if cfg is not None:
    y = observations(cfg, cell.name, issue, len(names))
    own = {arm: share_below(draws[arm], y[:, None])[:, 0] for arm in ARMS}
  return Station(cell.name, issue, halves, pits, simulated, own), names


def groups_by_rank(values: np.ndarray, groups: int = GROUPS) -> np.ndarray:
  """The group of each value, lowest first, in sizes that differ by one."""
  rank = np.empty(len(values), dtype=int)
  rank[np.argsort(values, kind="stable")] = np.arange(len(values))
  return rank * groups // len(values)


def less_month(values: np.ndarray, issue: np.ndarray) -> np.ndarray:
  """Each day's value less the mean of the days of its month."""
  month = np.unique(issue.astype("datetime64[M]"), return_inverse=True)[1]
  return values - (np.bincount(month, values) / np.bincount(month))[month]


def reliability(
  stations: Sequence[Station],
  arm: str,
  pair: int,
  *,
  within_months: bool = False,
  groups: int = GROUPS,
  boot: Bootstrap = BOOTSTRAP,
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
  within_months : bool, default=False
      Order the days by the deviation of their predicted tau from the mean of
      their month, rather than by the predicted tau.
  groups : int, default=5
      Groups of days per station.
  boot : Bootstrap, default=BOOTSTRAP
      The bootstrap of the intervals.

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
  n_boot = boot.n_boot
  rng = np.random.default_rng(boot.seed)
  counts = boot.counts(len(dates), rng)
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
      order = halves[h]
      if within_months:
        order = less_month(order, station.issue)
      group = groups_by_rank(order, groups)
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


def simulated_change(
  stations: Sequence[Station],
  arm: str,
  pair: int,
  source: str,
  *,
  n_sim: int = N_SIM,
  seed: int = SEED,
) -> dict[str, float]:
  """The change of tau when the observations are draws of a known copula.

  Parameters
  ----------
  stations : sequence of Station
      The stations.
  arm : str
      The estimator, whose predicted taus order the days.
  pair : int
      The pair's index in :func:`variable_pairs`.
  source : {"constant copula", "own copula"}
      What the observations are drawn from.
  n_sim, seed : int
      The number of simulations and their seed.

  Returns
  -------
  dict of str to float
      The mean over the simulations of the last less the first group's tau
      (``observed``), and its Monte Carlo standard error (``se``).
  """
  i, j = variable_pairs(3)[pair]
  rng = np.random.default_rng(seed)
  change = np.zeros(n_sim)
  for station in stations:
    draws = station.simulated[source][arm]
    n_days, n_draws = draws.shape[:2]
    day = np.arange(n_days)
    for h in (0, 1):
      # The other half of the draws has no part in the order of the days.
      pick = 2 * rng.integers(n_draws // 2, size=(n_sim, n_days)) + 1 - h
      seen = draws[day, pick]
      group = groups_by_rank(station.halves[arm][h, pair])
      for g, sign in ((GROUPS - 1, 1), (0, -1)):
        days = group == g
        change += sign * tau(seen[:, days, i], seen[:, days, j])
  change /= 2 * len(stations)
  return {
    "observed": float(change.mean()),
    "se": float(change.std(ddof=1) / np.sqrt(n_sim)),
  }


def checks(
  stations: Sequence[Station],
  arm: str,
  pair: int,
  *,
  boot: Bootstrap = BOOTSTRAP,
) -> pd.DataFrame:
  """The change between the last and the first group under each check.

  Parameters
  ----------
  stations : sequence of Station
      The stations.
  arm : str
      The estimator.
  pair : int
      The pair's index in :func:`variable_pairs`.
  boot : Bootstrap, default=BOOTSTRAP
      The bootstrap of the intervals; its seed is also the simulations'.

  Returns
  -------
  pandas.DataFrame
      One row per check: ``check``, ``predicted``, ``observed``, ``low``,
      ``high`` and ``se``.
  """
  rows: dict[str, dict[str, float]] = {}
  _, rows["within months"] = reliability(
    stations, arm, pair, within_months=True, boot=boot
  )
  if all(s.own for s in stations):
    own = [replace(s, pits=s.own[arm]) for s in stations]
    _, rows["own margins"] = reliability(own, arm, pair, boot=boot)
  for source in ("constant copula", "own copula"):
    rows[source] = simulated_change(stations, arm, pair, source, seed=boot.seed)
  table = pd.DataFrame.from_dict(rows, orient="index")
  columns = ["predicted", "observed", "low", "high", "se"]
  return table[columns].rename_axis("check").reset_index()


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


def positive(text: str) -> int:
  """A command-line value that must be a positive integer."""
  value = int(text)
  if value < 1:
    raise argparse.ArgumentTypeError(
      f"the value must be a positive integer; got {text}"
    )
  return value


def main(argv: list[str] | None = None) -> int:
  """Read a run's cells and write the four tables."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--cells", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument(
    "--context-length", type=int, nargs="+", default=[730, 365]
  )
  parser.add_argument("--workers", type=int, default=1)
  parser.add_argument("--config", type=Path)
  parser.add_argument("--data-dir", type=Path)
  parser.add_argument(
    "--n-boot",
    type=positive,
    default=N_BOOT,
    help="replicates of the bootstrap of every interval",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=SEED,
    help="seed of the bootstrap and of the simulations of checks.csv",
  )
  parser.add_argument(
    "--block",
    type=positive,
    default=None,
    help="dates per block of the bootstrap; round(n_dates ** (1 / 3)) if unset",
  )
  parser.add_argument(
    "--every",
    type=positive,
    default=None,
    help="keep the scored days a multiple of this many days after a "
    "station's first; every scored day if unset",
  )
  parser.add_argument(
    "--between",
    type=np.datetime64,
    nargs=2,
    metavar=("START", "END"),
    help="keep the scored days from START to END (ISO dates, both included); "
    "every scored day if unset",
  )
  args = parser.parse_args(argv)
  between = None
  if args.between is not None:
    start, end = (np.datetime64(d, "D") for d in args.between)
    if start > end:
      parser.error(
        f"--between must end on or after its start; got {start} > {end}"
      )
    between = (start, end)
  boot = Bootstrap(n_boot=args.n_boot, seed=args.seed, block=args.block)
  cfg = None
  if args.config is not None:
    cfg = load_config(args.config)
    if args.data_dir is not None:
      cfg = replace(cfg, data_dir=args.data_dir)
  read = partial(read_station, cfg=cfg, every=args.every, between=between)
  rows: dict[str, list[pd.DataFrame]] = {"fifths": [], "checks": []}
  changes, spreads = [], []
  finished: dict[int, list[Path]] = {}
  for length in args.context_length:
    finished[length] = [
      c
      for c in sorted(args.cells.iterdir())
      if re.fullmatch(rf"s\d+_L{length}", c.name) and (c / "DONE").exists()
    ]
    if not finished[length]:
      raise SystemExit(f"no finished station at L = {length} in {args.cells}")
  # Every cell's days are checked before any of them is read.
  for cell in (c for cells in finished.values() for c in cells):
    check_cell(cell)
  for length, cells in finished.items():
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
          table, change = reliability(stations, arm, p, boot=boot)
          tables = {
            "fifths": table,
            "checks": checks(stations, arm, p, boot=boot),
          }
          for kind, frame in tables.items():
            for at, (name, value) in enumerate(key.items()):
              frame.insert(at, name, value)
            rows[kind].append(frame)
          changes.append({**key, **change, **sizes})
  args.out.mkdir(parents=True, exist_ok=True)
  for name, frame in (
    ("fifths", pd.concat(rows["fifths"], ignore_index=True)),
    ("change", pd.DataFrame(changes)),
    ("spread", pd.DataFrame(spreads)),
    ("checks", pd.concat(rows["checks"], ignore_index=True)),
  ):
    frame.to_csv(args.out / f"{name}.csv", index=False)
    print(f"{name}\n{frame.round(4).to_string(index=False)}\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
