"""A step of A1's summary, first version, with the bootstrap's settings given.

    python again.py N_BOOT SEED collect ARGUMENTS OF npcc-application collect
    python again.py N_BOOT SEED constant CONFIG RUN STORED OUT
    python again.py N_BOOT SEED a1 ARGUMENTS OF npcc-summary a1

The commands take no settings for the bootstrap: every interval has the
defaults of ``date_block_interval``, which this script sets first. ``10000
2026`` are the defaults of the source it runs with.

``constant`` writes the constant copulas' summary tables from the scores that
the final job stored in ``STORED`` (``constant_log_scores.csv``,
``constant_draw_scores.csv`` and ``constant_checks.csv``) and the finished
cells of ``RUN``, as ``npcc-application constant`` does after it has fitted
the copulas and drawn from them. Nothing is fitted or drawn here.
"""

import sys
from pathlib import Path

import pandas as pd

from npcc.experiments.application import cli
from npcc.experiments.application.config import load_config
from npcc.experiments.application.constant import summarize_constant
from npcc.experiments.application.runner import collect_cells
from npcc.experiments.application.scores import date_block_interval
from npcc.experiments.summary import cli as summary_cli


def constant(config: str, run: str, stored: str, out: str) -> int:
  """Summarize the constant copulas' stored scores."""
  names = ("constant_log_scores", "constant_draw_scores", "constant_checks")
  tables = {
    name: pd.read_csv(
      Path(stored) / f"{name}.csv", float_precision="round_trip"
    )
    for name in names
  }
  cells, _ = collect_cells(
    load_config(config).with_backend("timesfm"), Path(run), fmt="csv"
  )
  Path(out).mkdir(parents=True)
  for name, frame in summarize_constant(tables, cells["log_scores"]).items():
    frame.to_csv(Path(out) / f"{name}.csv", index=False)
  return 0


def main() -> int:
  """Set the defaults and run the step."""
  n_boot, seed, step, *rest = sys.argv[1:]
  defaults = date_block_interval.__kwdefaults__
  assert set(defaults) == {"seed", "n_boot", "block"}
  defaults.update(n_boot=int(n_boot), seed=int(seed))
  if step == "constant":
    return constant(*rest)
  return {"collect": cli.main, "a1": summary_cli.main}[step]([step, *rest])


if __name__ == "__main__":
  raise SystemExit(main())
