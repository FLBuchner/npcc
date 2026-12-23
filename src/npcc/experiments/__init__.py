"""Experiment tooling for npcc: the simulation study and the application.

Requires the ``experiments`` extra (``pandas``, ``matplotlib``). The core
package (``import npcc``) does not import this subpackage, so it stays light.

The simulation study of the paper's three settings is
:mod:`npcc.experiments.study`, run from a TOML file::

    npcc-study --config configs/study_s1.toml --out results/s1

the weather application is :mod:`npcc.experiments.application`, run by
``npcc-application``, and the paper's tables come from the finished cells of
both through :mod:`npcc.experiments.summary`, run by ``npcc-summary``.
"""

from __future__ import annotations

from npcc.experiments._study import RunConfig
from npcc.experiments.study import StudyConfig, load_study, run_study

__all__ = ["RunConfig", "StudyConfig", "load_study", "run_study"]
