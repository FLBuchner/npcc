"""``npcc-summary a1`` with the bootstrap's settings given.

    python summary_again.py N_BOOT SEED ARGUMENTS OF npcc-summary a1

The command takes no settings for the bootstrap: every interval has the
defaults of ``date_block_interval`` or, through ``paired_difference``, of
``Bootstrap``, which this script sets first. ``10000 2026`` are the defaults
of the source it runs with.
"""

import sys

from npcc.experiments.application.scores import Bootstrap, date_block_interval
from npcc.experiments.summary import cli


def main() -> int:
  """Set the defaults and run the command."""
  n_boot, seed, *rest = sys.argv[1:]
  defaults = date_block_interval.__kwdefaults__
  assert set(defaults) == {"seed", "n_boot", "block"}
  defaults.update(n_boot=int(n_boot), seed=int(seed))
  assert Bootstrap.__init__.__defaults__ == (10_000, 2026, None)
  Bootstrap.__init__.__defaults__ = (int(n_boot), int(seed), None)
  assert Bootstrap() == Bootstrap(int(n_boot), int(seed), None)
  return cli.main(["a1", *rest])


if __name__ == "__main__":
  raise SystemExit(main())
