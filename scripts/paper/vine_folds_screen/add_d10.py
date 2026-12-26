"""Run the study CLI with add_arms restricted to the d = 10 cells."""

import npcc.experiments.study.runner as runner
from npcc.experiments.study import cli

_resolve = runner.resolve_cells


def resolve_d10(*args, **kwargs):
  return [c for c in _resolve(*args, **kwargs) if c.d == 10]


runner.resolve_cells = resolve_d10
raise SystemExit(cli.main())
