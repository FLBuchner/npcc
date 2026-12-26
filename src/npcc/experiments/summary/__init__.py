"""The paper's tables and figure inputs, from the studies' finished cells.

:func:`~npcc.experiments.summary.collect.collect` reads the cells of one or
more output directories without writing to them;
:mod:`~npcc.experiments.summary.simulation` builds S1 to S5's tables,
:mod:`~npcc.experiments.summary.application` A1's, and
:mod:`~npcc.experiments.summary.sanity` applies the experiment plan's stop
rules. From the command line::

    npcc-summary s1 --in OUT_DIR [--in OTHER_PART] --out summaries/s1
"""

from __future__ import annotations

from npcc.experiments.summary.collect import Collected, collect
from npcc.experiments.summary.sanity import check_cells

__all__ = ["Collected", "check_cells", "collect"]
