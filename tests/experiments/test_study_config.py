"""The study configuration: what a TOML file may say, and what it refuses."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from npcc.core import UnknownBackendError
from npcc.experiments.study.config import (
  Cell,
  DgpSpec,
  ForecastingSpec,
  StudyConfig,
  load_study,
)

_ROOT = Path(__file__).resolve().parents[2]

_BASE = """
[study]
name = "unit"
settings = ["unconditional", "iid"]
d = [3, 5]
n = [100]
reps = 2
backends = ["normal-quantile"]
{extra}

[[study.dgps]]
label = "a"
kind = "vine"
unconditional_params = {{ fixed_x = {{ x1 = 0.5 }} }}
"""


def _write(tmp_path: Path, extra: str = "", text: str | None = None) -> Path:
  path = tmp_path / "study.toml"
  path.write_text(_BASE.format(extra=extra) if text is None else text)
  return path


def test_a_minimal_study_takes_the_documented_defaults(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """Left-out keys must take the plan's defaults, written once on the fields.

  A default that drifted from the plan -- the number of members, the
  folds, the test design -- would change every cell without a config saying
  so.
  """
  config = load_study(_write(tmp_path))
  assert config.k_max == 5
  assert config.pit_folds == (5,)
  assert (config.test_points, config.test_prefixes) == (2**14, ())
  assert config.sample_draws == 0
  assert config.decompositions == ("chain", "vine")
  assert config.copula_transform == "probit"
  assert config.independence is True
  cells = config.cells()
  assert len(cells) == 2 * 2 * 2
  assert len({c.key for c in cells}) == len(cells)


@pytest.mark.parametrize(
  ("extra", "match"),
  [
    ('colour = "red"', "unknown"),
    ('metrics = ["kl"]', "unknown"),
    ('decompositions = ["tree"]', "unknown"),
    ("pit_folds = [0]", "pit_folds"),
    ("k_max = 0", "k_max"),
    ("test_prefixes = [16384]", "test_prefixes"),
    ("test_prefixes = [8, 8]", "test_prefixes"),
    ("sample_draws = -1", "sample_draws"),
    ('margin_transform = "tanh"', "margin_transform"),
    ("backend_kwargs = { tabicl = {} }", "backends the study uses"),
    ("decomposition_max_d = { tree = 3 }", "decomposition_max_d"),
  ],
)
def test_an_unknown_or_out_of_range_key_is_refused(
  register_hermetic_backends: None, tmp_path: Path, extra: str, match: str
) -> None:
  """A key the loader does not know, or cannot honor, must fail at load.

  Ignoring it would run hours of cells without the setting the config asked
  for.
  """
  with pytest.raises(ValueError, match=match):
    load_study(_write(tmp_path, extra))


def test_an_unknown_backend_is_refused(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A misspelled backend must fail at load, not in the first cell."""
  text = _BASE.format(extra="").replace("normal-quantile", "normal-quantil")
  with pytest.raises(UnknownBackendError):
    load_study(_write(tmp_path, text=text))


def test_a_backend_no_setting_serves_is_refused(
  register_hermetic_backends: None,
  register_ar_forecaster: None,
  tmp_path: Path,
) -> None:
  """A forecaster in a study without forecasting would form no cell.

  Dropping it silently would leave a requested backend out of every table.
  """
  text = _BASE.format(extra="").replace(
    '"normal-quantile"', '"normal-quantile", "ar-forecaster"'
  )
  with pytest.raises(ValueError, match="none of which the study runs"):
    load_study(_write(tmp_path, text=text))


def test_the_forecasting_setting_is_refused_after_validation(
  register_hermetic_backends: None,
  register_ar_forecaster: None,
  tmp_path: Path,
) -> None:
  """Forecasting is validated, then refused with what it waits on.

  A config that names it must not run part of a study silently, and a typo
  in its table must still be reported first.
  """
  extra = """
[study.forecasting]
context_lengths = [365, 730]
test_steps = 365
"""
  text = (
    _BASE.format(extra="")
    .replace('["unconditional", "iid"]', '["iid", "forecasting"]')
    .replace('"normal-quantile"', '"normal-quantile", "ar-forecaster"')
    + extra
  )
  with pytest.raises(NotImplementedError, match="ts-decompositions"):
    load_study(_write(tmp_path, text=text))
  with pytest.raises(ValueError, match="history"):
    load_study(
      _write(
        tmp_path, text=text.replace("test_steps", 'history = "y"\ntest_steps')
      )
    )
  with pytest.raises(NotImplementedError, match="quantile_levels"):
    ForecastingSpec(context_lengths=(365,), test_steps=10, quantile_levels=21)


def test_a_reference_arm_the_study_does_not_run_is_refused(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A summary against a missing arm would have nothing to pair with."""
  extra = '[study.reference]\nbackend = "tabicl"\ndecomposition = "vine"'
  with pytest.raises(ValueError, match="study.reference"):
    load_study(_write(tmp_path, extra))


def test_a_grown_axis_keeps_the_signature(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """Adding an ``n`` or a replicate must keep every finished cell resumable.

  The axes choose which cells run, not what a cell computes; folding them
  into the signature would refuse every resume of a grown grid.
  """
  config = load_study(_write(tmp_path))
  grown = replace(config, ns=(100, 200), reps=4)
  assert grown.signature(1) == config.signature(1)
  assert replace(config, k_max=4).signature(1) != config.signature(1)
  assert {c.key for c in config.cells()} <= {c.key for c in grown.cells()}


def test_a_decomposition_stops_at_its_largest_d(
  register_hermetic_backends: None,
) -> None:
  """A vine capped at a dimension must not be fitted above it.

  The cost study runs the chain further than the vine; fitting the vine
  there would spend most of the budget on cells the plan leaves out.
  """
  config = StudyConfig(
    name="cap",
    settings=("iid",),
    dims=(5, 50),
    ns=(100,),
    reps=1,
    backends=("normal-quantile",),
    dgps=(DgpSpec("a", "A"),),
    decomposition_max_d={"vine": 20},
  )
  assert config.decompositions_at(5) == ("chain", "vine")
  assert config.decompositions_at(50) == ("chain",)


def test_the_tll_reference_runs_in_unconditional_cells_of_its_own(
  register_hermetic_backends: None,
) -> None:
  """The TLL reference must get one cell per replicate, unconditional only.

  It has margins of its own, so a TLL cell per margin backend would fit the
  same estimator several times, and an i.i.d. one has no covariates to use.
  """
  config = StudyConfig(
    name="tll",
    settings=("unconditional", "iid"),
    dims=(5,),
    ns=(500,),
    reps=3,
    backends=("normal-quantile",),
    dgps=(DgpSpec("a", "A"),),
    pit_folds=(1, 5),
    references=("tll",),
  )
  tll: list[Cell] = [c for c in config.cells() if c.backend == "tll"]
  assert len(tll) == 3
  assert {c.setting for c in tll} == {"unconditional"}
  assert {c.pit_folds for c in tll} == {1}


@pytest.mark.parametrize(
  "path",
  # The new runner's configs; the older study_*.toml belong to other runners.
  [
    _ROOT / "configs" / f"study_{name}.toml"
    for name in ("example", "p0", "s1", "s2", "s4_k", "s4_pit", "s5")
  ],
  ids=lambda p: p.stem,
)
def test_every_shipped_study_config_loads(path: Path) -> None:
  """A shipped config that fails to load would fail its run at once."""
  config = load_study(path)
  assert config.cells()
