"""A1 again on later test days, with the fits of the present results.

The confirmation run evaluates the corrected copula step of A1
(:mod:`~npcc.experiments.application.corrected`) on test days the results
have never used. Everything fitted stays as it was: the training days, and
so every training sample, fold, seed, order and structure, are those of the
stored run. Only the margins of the new test days are new. This module makes
them, as a finished cell of the stored run would hold them, so the corrected
stage reads a confirmation cell as it reads a stored one::

    python -m npcc.experiments.application.confirmation margins \\
      --config CONFIRM.toml --stored RUN --out MARGINS
    python -m npcc.experiments.application.corrected run \\
      --config CONFIRM.toml --run MARGINS ... --out OUT

**The configuration.** The stored run's, with a later ``test`` and the days
between the two periods as ``history``: loaded as the forecasters' past, in
no training sample and never scored
(:class:`~npcc.experiments.application.data.CaseSelection`).

**A cell's margins.** The station is loaded under that configuration, the
three margins are fitted on its whole series and read at the test rows
alone (:func:`~npcc.experiments.application.forecast.fit_margins` with
``test_only``), each test row from its own window: the days before it,
pending rows excluded, history included. The training rows' PITs and log
densities are copied from the stored cell, after checking that the two
series agree on every training row. ``predictions.npz`` and ``draws.npz``
are written in the stored cell's layout: the issues, test rows, PITs, log
densities and test quantiles, and the draws of the independence copula on
every seventh scored day, which the corrected stage checks its read-out
against (on every scored day, the corrected stage draws from the rebuilt
read-out, as it does for a stored cell).

**The training days.** ``check-training`` compares, without a forecast,
the training days a configuration gives with a stored corrected run's
(``train_issue``) and the chain's orders with its members, station by
station. It reads which values of the test days are present, and no value,
so it needs no go.

**The seal.** Test days from :data:`~npcc.experiments.application.seal.
SEALED_FROM` on are read only with the go
(:mod:`~npcc.experiments.application.seal`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import torch

from npcc.core import draw_orders
from npcc.experiments._study import code_provenance, replace_text
from npcc.experiments.application.config import load_config
from npcc.experiments.application.data import load_station
from npcc.experiments.application.forecast import (
  common_uniforms,
  fit_margins,
  inverse_margins,
  marginal_rows,
  scored_issues,
)
from npcc.experiments.application.runner import (
  Cell,
  _save_npz,
  application_cells,
  load_series,
)
from npcc.experiments.application.scores import VARIABLES
from npcc.experiments.application.seal import check_unsealed
from npcc.experiments.application.series import MODELED, daily_series
from npcc.experiments.corrected import CHAIN
from npcc.experiments.study._timing import StepTimer

if TYPE_CHECKING:
  from collections.abc import Sequence

  from npcc.experiments.application.config import ApplicationConfig

__all__ = ["copy_training", "main", "margins_cell", "training_check"]

logger = logging.getLogger(__name__)


def copy_training(
  issue: np.ndarray,
  train: np.ndarray,
  stored_issue: np.ndarray,
  stored: np.ndarray,
) -> np.ndarray:
  """The stored values at the training rows, NaN elsewhere.

  Parameters
  ----------
  issue : numpy.ndarray of datetime64
      The new series' issues.
  train : numpy.ndarray of bool
      Its training rows.
  stored_issue : numpy.ndarray of datetime64
      The stored series' issues.
  stored : numpy.ndarray, shape (len(stored_issue), d)
      The stored values.

  Returns
  -------
  numpy.ndarray, shape (len(issue), d)
      ``stored`` at the training rows, NaN at every other row.

  Raises
  ------
  ValueError
      If the two series do not start on the same issue and agree on every
      issue up to the last training row.
  """
  rows = np.flatnonzero(train)
  last = int(rows[-1]) + 1 if len(rows) else 0
  if last > len(stored_issue) or not np.array_equal(
    issue[:last], stored_issue[:last]
  ):
    raise ValueError(
      f"the stored series must hold the new series' issues up to its last "
      f"training row, row by row; got {len(stored_issue)} stored issues "
      f"against {last} needed"
    )
  out = np.full((len(issue), stored.shape[1]), np.nan)
  out[rows] = stored[rows]
  return out


def margins_cell(
  cfg: ApplicationConfig,
  cell: Cell,
  stored_dir: Path,
  cell_dir: Path,
  device: str,
  check_every: int = 7,
) -> dict[str, object]:
  """Write one confirmation cell's margins in a stored cell's layout.

  Parameters
  ----------
  cfg : ApplicationConfig
      The confirmation run's settings.
  cell : Cell
      The cell.
  stored_dir : pathlib.Path
      The stored run's cell, whose ``predictions.npz`` gives the training
      rows' PITs and log densities.
  cell_dir : pathlib.Path
      Where the cell is written.
  device : str
      The forecasters' device.
  check_every : int, default=7
      The independence copula's draws, which the corrected stage checks
      its read-out against, are made on every ``check_every``-th scored day
      only, counted from the first test day.

  Returns
  -------
  dict
      The cell's checks: its training, test and scored days, the seconds and
      the device.
  """
  start = time.perf_counter()
  series = load_series(cfg, cell)
  timer = StepTimer(
    torch.device(device),
    {
      "station": cell.station,
      "context_length": cell.context_length,
      "backend": cfg.backend,
    },
  )
  margins = fit_margins(series, device, timer, test_only=True)
  tests = np.flatnonzero(series.test)
  train = series.training_rows()
  with np.load(stored_dir / "predictions.npz") as stored:
    stored_issue = stored["issue"]
    stored_pits, stored_logpdf = stored["pits"], stored["logpdf"]
  pits = copy_training(series.issue, train, stored_issue, stored_pits)
  logpdf = copy_training(series.issue, train, stored_issue, stored_logpdf)
  pits[tests], logpdf[tests] = margins.pits[tests], margins.logpdf[tests]
  scored = scored_issues(series)
  day = series.issue[scored].astype("datetime64[D]").astype(np.int64)
  checked = scored[(day - day[0]) % check_every == 0]
  _, levels = common_uniforms(series, checked)
  with timer.step("score"):
    independence = inverse_margins(series, margins, levels, checked, device)
  cell_dir.mkdir(parents=True, exist_ok=True)
  _save_npz(
    cell_dir / "predictions.npz",
    {
      "issue": series.issue,
      "test": series.test,
      "pits": pits,
      "logpdf": logpdf,
      "quantiles": margins.quantiles,
    },
  )
  _save_npz(
    cell_dir / "draws.npz",
    {
      "issue": series.issue[checked],
      "variables": np.array(VARIABLES),
      "independence": independence.astype(np.float32),
    },
  )
  pd.DataFrame(marginal_rows(series, margins)).to_csv(
    cell_dir / "margins.csv", index=False
  )
  pd.DataFrame(timer.rows).to_csv(cell_dir / "timing.csv", index=False)
  checks: dict[str, object] = {
    "station": cell.station,
    "context_length": cell.context_length,
    "training_days": int(train.sum()),
    "test_days": len(tests),
    "scored_days": len(scored),
    "first_test_issue": str(series.issue[tests[0]]),
    "last_test_issue": str(series.issue[tests[-1]]),
    "seconds": time.perf_counter() - start,
    "device_name": timer.device_name,
  }
  replace_text(cell_dir / "check.json", json.dumps(checks, indent=2) + "\n")
  replace_text(cell_dir / "DONE", "")
  return checks


def training_check(
  cfg: ApplicationConfig,
  cell: Cell,
  stored_dir: Path,
  corrected_dir: Path,
) -> dict[str, object]:
  """Compare a cell's training days and orders with the stored ones.

  No value is read and no forecast is made: the station is loaded with the
  presence of its values alone
  (:func:`~npcc.experiments.application.data.load_station`), its training
  rows are those of the configuration, and the rows a fit reads are those
  among them with a stored PIT, as :func:`copy_training` copies them.

  Parameters
  ----------
  cfg : ApplicationConfig
      The settings, such as the confirmation run's.
  cell : Cell
      The cell.
  stored_dir : pathlib.Path
      The stored run's cell, with ``predictions.npz``.
  corrected_dir : pathlib.Path
      The stored corrected cell, with ``draws.npz`` (``train_issue``) and
      ``members.csv``.

  Returns
  -------
  dict
      ``training_days`` (the configuration's) and ``stored_days``, and
      whether the days (``same_days``) and the chain's orders
      (``same_orders``) agree.
  """
  data = load_station(
    cfg.data_dir, cell.station, cfg.selection, sha256=None, presence_only=True
  )
  series = daily_series(data, cfg, cell.context_length)
  train = series.training_rows()
  with np.load(stored_dir / "predictions.npz") as stored:
    pits = copy_training(series.issue, train, stored["issue"], stored["pits"])
  with np.load(corrected_dir / "draws.npz") as stored:
    expected = stored["train_issue"]
  days = series.issue[train & np.isfinite(pits).all(axis=1)]
  orders = draw_orders(len(MODELED), [cfg.base_seed + j for j in range(cfg.k)])
  members = pd.read_csv(corrected_dir / "members.csv")
  stored_orders = set(members.loc[members["arm"] == CHAIN, "described"])
  return {
    "station": cell.station,
    "context_length": cell.context_length,
    "training_days": len(days),
    "stored_days": len(expected),
    "same_days": bool(np.array_equal(days, np.asarray(expected, days.dtype))),
    "same_orders": stored_orders
    == {json.dumps([int(v) for v in o]) for o in orders},
  }


def check_training(args: argparse.Namespace) -> int:
  """Compare every cell's training days and orders with the stored ones.

  Parameters
  ----------
  args : argparse.Namespace
      The parsed command line.

  Returns
  -------
  int
      0 if every cell agrees, 1 otherwise.
  """
  cfg = load_config(args.config)
  if args.backend is not None:
    cfg = cfg.with_backend(args.backend)
  stations = None if args.stations is None else tuple(args.stations)
  rows = [
    training_check(
      cfg,
      cell,
      cast("Path", args.stored) / "cells" / cell.key,
      cast("Path", args.corrected) / "cells" / cell.key,
    )
    for cell in application_cells(cfg, stations)
  ]
  table = pd.DataFrame(rows)
  if args.out is not None:
    table.to_csv(args.out, index=False)
  passed = bool((table["same_days"] & table["same_orders"]).all())
  logger.info(
    "%d cells: training days and orders %s",
    len(table),
    "agree" if passed else "DIFFER",
  )
  return 0 if passed else 1


def margins(args: argparse.Namespace) -> int:
  """Write every pending confirmation cell's margins at ``--out``.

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
      If ``--out`` lies inside ``--stored``.
  """
  cfg = load_config(args.config)
  if args.backend is not None:
    cfg = cfg.with_backend(args.backend)
  check_unsealed(cfg.selection.test[1], "the confirmation margins")
  out = cast("Path", args.out).resolve()
  stored = cast("Path", args.stored).resolve()
  if out == stored or stored in out.parents:
    raise ValueError(f"--out must lie outside the stored run; got {out}")
  stations = None if args.stations is None else tuple(args.stations)
  cells = application_cells(cfg, stations)
  if args.shard is not None:
    index, count = (int(v) for v in args.shard.split("/"))
    cells = [c for i, c in enumerate(cells) if i % count == index]
  (out / "cells").mkdir(parents=True, exist_ok=True)
  replace_text(
    out / "confirmation.json",
    json.dumps(
      {
        "config": str(args.config),
        "stored": str(stored),
        "settings": cfg.echo(),
        "commit": code_provenance()["npcc_commit"],
      },
      indent=2,
      default=str,
    )
    + "\n",
  )
  for cell in cells:
    dest = out / "cells" / cell.key
    if (dest / "DONE").exists():
      continue
    source = stored / "cells" / cell.key
    if not (source / "DONE").exists():
      raise ValueError(
        f"--stored must hold the finished cell {cell.key}; got none at {source}"
      )
    checks = margins_cell(
      cfg, cell, source, dest, args.device, args.check_every
    )
    logger.info("%s: %.1f s", cell.key, checks["seconds"])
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
    prog="python -m npcc.experiments.application.confirmation",
    description=(__doc__ or "").split("\n")[0],
  )
  sub = parser.add_subparsers(dest="command", required=True)
  p = sub.add_parser("margins", help="the test days' margins of every cell")
  p.add_argument("--config", type=Path, required=True)
  p.add_argument("--stored", type=Path, required=True)
  p.add_argument("--backend")
  p.add_argument("--stations", type=int, nargs="+")
  p.add_argument("--shard")
  p.add_argument("--device", default="cuda")
  p.add_argument("--check-every", type=int, default=7)
  p.add_argument("--out", type=Path, required=True)
  t = sub.add_parser(
    "check-training",
    help="training days and orders against the stored ones, no forecast",
  )
  t.add_argument("--config", type=Path, required=True)
  t.add_argument("--stored", type=Path, required=True)
  t.add_argument("--corrected", type=Path, required=True)
  t.add_argument("--backend")
  t.add_argument("--stations", type=int, nargs="+")
  t.add_argument("--out", type=Path)
  args = parser.parse_args(argv)
  logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
  )
  try:
    return {"margins": margins, "check-training": check_training}[args.command](
      args
    )
  except ValueError as error:
    parser.error(str(error))
  return 2


if __name__ == "__main__":
  sys.exit(main())
