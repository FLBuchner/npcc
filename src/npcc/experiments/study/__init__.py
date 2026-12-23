"""The simulation study of the paper's three settings and two decompositions.

A study is a TOML file (:mod:`npcc.experiments.study.config`) swept by
:func:`~npcc.experiments.study.runner.run_study`, or from the command line
by ``npcc-study`` (:mod:`npcc.experiments.study.cli`).
"""

from __future__ import annotations

from npcc.experiments.study.config import StudyConfig, load_study
from npcc.experiments.study.runner import run_study, summarize_study

__all__ = ["StudyConfig", "load_study", "run_study", "summarize_study"]
