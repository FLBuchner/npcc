"""Each reported cell's pseudo-observations, written beside a summary.

Hermetic: the truth is :mod:`tests.experiments._study_dgp`'s Gaussian law,
the margins are the closed-form ``Normal(0, 1)`` backend, or the
linear-Gaussian one where a transform must follow the data, and the
forecasting cells are fitted by the AR forecaster.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
import torch

from npcc.core import RosenblattChaincop, RosenblattVinecop
from npcc.experiments._study import RunConfig
from npcc.experiments.dgps import sobol_test_points
from npcc.experiments.study import runner
from npcc.experiments.study.config import DgpSpec, ForecastingSpec, StudyConfig
from npcc.experiments.summary import cli as summary_cli
from npcc.experiments.summary import pseudo_obs
from npcc.experiments.summary.collect import (
  SELECTION_TABLES,
  STUDY_TABLES,
  Adopted,
  collect,
)
from tests.experiments import _study_dgp

TRUTHS = runner.Truths(
  draw_dgp=_study_dgp.draw_dgp,
  test_points=sobol_test_points,
  draw_series=_study_dgp.draw_series,
)
README = Path(__file__).resolve().parents[2] / "scripts" / "paper" / "README.md"


def _config(**changes: Any) -> StudyConfig:
  base = StudyConfig(
    name="pseudo",
    settings=("unconditional", "iid"),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("normal-quantile",),
    dgps=(
      DgpSpec("gauss", "gauss", unconditional_params={"fixed_x": {"x1": 0.5}}),
    ),
    k_max=2,
    test_points=32,
    references=("tll",),
    noise_feature_seed=0,
    device="cpu",
  )
  return replace(base, **changes)


def _run(config: StudyConfig, out: Path) -> None:
  run = RunConfig(out=out, device="cpu", fmt="csv")
  runner.run_study(config, run, resume=True, truths=TRUTHS)


def _write(
  config: StudyConfig, inputs: list[Path], out: Path, **kwargs: Any
) -> pd.DataFrame:
  collected = collect(inputs, SELECTION_TABLES, "csv", **kwargs)
  return pseudo_obs.write_pseudo_obs(
    collected, [config], out, base_seed=317, truths=TRUTHS
  )


def _cells(out: Path) -> list[Path]:
  return sorted(p for p in (out / "cells").iterdir() if p.is_dir())


def _digest(root: Path) -> dict[str, str]:
  """Every file under ``root`` and its hash."""
  return {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(root.rglob("*"))
    if p.is_file()
  }


@pytest.mark.usefixtures("register_hermetic_backends")
def test_the_file_holds_the_three_arrays_and_their_provenance(
  tmp_path: Path,
) -> None:
  """Each cell's file must hold the keys and shapes the copulas read.

  A constant copula reads ``train`` to fit and ``test`` and ``test_true`` to
  evaluate; a missing key, a transposed array or a test set of another size
  would fail far from here, or score the wrong points. ``meta`` must name
  the cell and the folder it was read from, so a reader can tell a rerun's
  copy from the first run's.
  """
  config = _config()
  _run(config, tmp_path / "run")
  table = _write(config, [tmp_path / "run"], tmp_path / "obs")
  assert set(table["status"]) == {"pass"}
  assert len(table) == 2
  for cell in _cells(tmp_path / "run"):
    obs = pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / cell.name)
    assert obs is not None
    with np.load(
      tmp_path / "obs" / "cells" / cell.name / "pseudo_obs.npz"
    ) as f:
      assert sorted(f.files) == ["meta", "test", "test_true", "train"]
    assert obs.train.shape == (60, 3)
    assert obs.test.shape == obs.test_true.shape == (32, 3)
    for array in (obs.train, obs.test, obs.test_true):
      assert array.dtype == np.float64
      assert ((array > 0) & (array < 1)).all()
    assert obs.meta["cell"] == cell.name
    assert obs.meta["source"] == "fit"
    assert obs.meta["pit_folds"] == 5
    assert obs.meta["source_dir"] == str(tmp_path / "run")
    assert obs.meta["train_rows"] == [[0, 60]]
    assert obs.meta["clip"] == pytest.approx(1e-10)
  counts = json.loads((tmp_path / "obs" / "pseudo_obs_check.json").read_text())
  assert counts == {"pass": 2}


@pytest.mark.usefixtures(
  "register_hermetic_backends", "register_linear_gaussian_backend"
)
def test_train_is_what_every_copula_estimator_received(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """``train`` must be, bit for bit, what the chain, vine and TLL vine got.

  A constant copula fitted on other rows -- in-sample transforms, a clamp on
  the way, another fold assignment -- would differ from the conditional
  estimators in its data as well as in its copula. The transforms must also
  be out of fold: the margins refitted on every row and read in sample must
  give other values, or the training transforms leak each row's response.
  ``test_true`` must be the truth's transforms the copula KL was scored at.
  """
  seen: list[np.ndarray] = []
  truths: list[np.ndarray] = []

  def spy(cls: type, data: torch.Tensor, *args: Any, **kw: Any) -> Any:
    seen.append(data.detach().cpu().numpy().copy())
    return fits[cls](cls, data, *args, **kw)

  fits = {
    RosenblattChaincop: RosenblattChaincop.fit,
    RosenblattVinecop: RosenblattVinecop.fit,
  }
  monkeypatch.setattr(RosenblattChaincop, "fit", spy)
  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  from_data = pv.Vinecop.from_data

  def tll(data: np.ndarray, *args: Any, **kw: Any) -> Any:
    seen.append(np.asarray(data).copy())
    return from_data(data, *args, **kw)

  monkeypatch.setattr(pv.Vinecop, "from_data", tll)
  design = runner._test_design

  def spy_design(*args: Any, **kw: Any) -> runner.TestDesign:
    test = design(*args, **kw)
    truths.append(test.u_true.numpy().copy())
    return test

  monkeypatch.setattr(runner, "_test_design", spy_design)
  config = _config(
    settings=("iid",),
    backends=("linear-gaussian",),
    references=(),
    noise_feature_seed=None,
  )
  _run(config, tmp_path / "run")
  monkeypatch.undo()
  _write(config, [tmp_path / "run"], tmp_path / "obs")
  (cell,) = _cells(tmp_path / "run")
  obs = pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / cell.name)
  assert obs is not None
  assert len(seen) >= 2 * config.k_max
  for data in seen:
    np.testing.assert_array_equal(data, obs.train)
  np.testing.assert_array_equal(truths[0], obs.test_true)
  (spec,) = runner.resolve_cells(config, 317, TRUTHS)
  fitted = runner._fit_margins(spec, config, 317, torch.device("cpu"), TRUTHS)
  np.testing.assert_array_equal(fitted.u.numpy(), obs.train)
  in_sample = torch.stack(
    [m.cdf(fitted.y[:, j], x=fitted.x) for j, m in enumerate(fitted.margins)],
    dim=1,
  )
  assert not np.allclose(in_sample.numpy(), obs.train, rtol=0, atol=1e-6)
  np.testing.assert_array_equal(fitted.u_test.numpy(), obs.test)


@pytest.mark.usefixtures("register_ar_forecaster")
def test_a_forecasting_cell_trains_on_complete_rows_before_the_test_part(
  tmp_path: Path,
) -> None:
  """A series' ``train`` must stop before the first test step, warm-up out.

  Its copula estimators are fitted on the whole series, test steps
  included, so a file holding every stored row would fit the constant
  copula on the steps it is scored on; one keeping the warm-up's missing
  rows would hand a fit NaNs.
  """
  config = StudyConfig(
    name="pseudo-s3",
    settings=("forecasting",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("ar-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    k_max=2,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=20),
    device="cpu",
  )
  _run(config, tmp_path / "run")
  table = _write(config, [tmp_path / "run"], tmp_path / "obs")
  assert set(table["status"]) == {"pass"}
  (cell,) = _cells(tmp_path / "run")
  stored = runner.read_copula_data(cell)
  obs = pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / cell.name)
  assert stored is not None and obs is not None
  before = stored["u"][:60]
  complete = np.isfinite(before).all(axis=1)
  assert not complete.all()
  np.testing.assert_array_equal(obs.train, before[complete])
  assert np.isfinite(obs.train).all()
  start = int(np.flatnonzero(complete)[0])
  assert obs.meta["train_rows"] == [[start, 60]]
  np.testing.assert_array_equal(obs.test, stored["u"][60:80])
  assert obs.test_true.shape == (20, 3)


@pytest.mark.usefixtures("register_hermetic_backends")
def test_each_cell_is_read_from_the_copy_the_summary_reports(
  tmp_path: Path,
) -> None:
  """A rerun that supersedes a cell must supply that cell's file.

  The constant copulas are paired with the arms the summary reads; taken
  from the first run, they would be fitted on margins other than those of
  the arms they are compared with. A cell only the first run holds is still
  read from there, and one that stored no transforms is listed, not
  skipped. A second pass into the same root, once the rerun has finished,
  must pick up its cells.
  """
  config = _config()
  _run(config, tmp_path / "first")
  shutil.copytree(tmp_path / "first", tmp_path / "rerun")
  old, new = _cells(tmp_path / "first")
  shutil.rmtree(tmp_path / "rerun" / "cells" / old.name)
  (old / runner.COPULA_DATA).unlink()
  (new / runner.COPULA_DATA).unlink()
  inputs = [tmp_path / "first", tmp_path / "rerun"]
  supersede = [(tmp_path / "first", tmp_path / "rerun")]
  table = _write(config, inputs, tmp_path / "obs", supersede=supersede)
  rows = table.set_index("cell")
  assert rows.loc[old.name, "status"] == "unstored"
  assert rows.loc[new.name, "status"] == "pass"
  assert rows.loc[new.name, "source_dir"] == str(tmp_path / "rerun")
  obs = pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / new.name)
  assert obs is not None
  assert obs.meta["source_dir"] == str(tmp_path / "rerun")
  assert (
    pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / old.name) is None
  )
  _run(config, tmp_path / "again")
  shutil.copytree(
    tmp_path / "again" / "cells" / old.name,
    tmp_path / "rerun" / "cells" / old.name,
  )
  table = _write(config, inputs, tmp_path / "obs", supersede=supersede)
  assert set(table["status"]) == {"pass"}
  assert pseudo_obs.read_pseudo_obs(tmp_path / "obs" / "cells" / old.name)


@pytest.mark.usefixtures("register_hermetic_backends")
def test_the_choice_of_cells_is_the_full_summarys(tmp_path: Path) -> None:
  """The tables the pass reads must choose the cells the summary reads.

  It reads the cells, scores and arms tables alone; if another table
  decided a cell's copy or its refusal under an adopted training, the
  constant copulas would be paired with cells the summary leaves out. Here
  every cell holds the study's vine and none the adopted training, so the
  summary refuses them all.
  """
  _run(_config(), tmp_path / "run")
  adopt = [Adopted("vine-folds2")]
  light = collect([tmp_path / "run"], SELECTION_TABLES, "csv", adopt=adopt)
  full = collect([tmp_path / "run"], STUDY_TABLES, "csv", adopt=adopt)
  assert len(full.refused) == 2
  pd.testing.assert_frame_equal(light.sources, full.sources)
  pd.testing.assert_frame_equal(light.refused, full.refused)


@pytest.mark.usefixtures("register_hermetic_backends")
def test_a_truth_that_no_longer_matches_the_stored_one_fails_loudly(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A cell whose truth drawn again differs from its stored one must fail.

  ``test_true`` is not stored; it is drawn again from the cell's seeds. If
  the truth or its sampler changed since the cell ran, the constant copulas'
  copula KL would be scored at another truth's transforms. The cell must be
  kept out of ``cells/``, its difference reported, and the command must
  exit with an error.
  """
  config = _config()
  _run(config, tmp_path / "run")
  cell = _cells(tmp_path / "run")[0]
  points = pd.read_csv(cell / "points.csv")
  points["true_copula_logpdf"] += 1e-6
  points.to_csv(cell / "points.csv", index=False)
  path = tmp_path / "study.toml"
  path.write_text(_TOML)
  monkeypatch.setattr(
    summary_cli,
    "write_pseudo_obs",
    partial(pseudo_obs.write_pseudo_obs, truths=TRUTHS),
  )
  argv = [
    "s2",
    "--in",
    str(tmp_path / "run"),
    "--config",
    str(path),
    "--out",
    str(tmp_path / "obs"),
    "--format",
    "csv",
    "--pseudo-obs",
  ]
  assert summary_cli.main(argv) == 1
  table = pd.read_csv(tmp_path / "obs" / "pseudo_obs_check.csv")
  rows = table.set_index("cell")
  assert rows.loc[cell.name, "status"] == "fail"
  assert rows.loc[cell.name, "true_copula_logpdf_diff"] == pytest.approx(1e-6)
  assert not (tmp_path / "obs" / "cells" / cell.name).exists()
  assert (tmp_path / "obs" / "failed" / cell.name / "pseudo_obs.npz").exists()
  others = table[table["cell"] != cell.name]
  assert set(others["status"]) == {"pass"}
  assert (others["true_copula_logpdf_diff"] == 0).all()


@pytest.mark.usefixtures("register_hermetic_backends")
def test_the_pass_writes_nothing_under_an_input(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No input file may change and none may be added.

  The inputs are finished runs, some still read by running jobs and by the
  paper's summaries; a pass that touched one would change a cited result.
  """
  config = _config()
  _run(config, tmp_path / "run")
  before = _digest(tmp_path / "run")
  path = tmp_path / "study.toml"
  path.write_text(_TOML)
  monkeypatch.setattr(
    summary_cli,
    "write_pseudo_obs",
    partial(pseudo_obs.write_pseudo_obs, truths=TRUTHS),
  )
  common = ["s2", "--in", str(tmp_path / "run"), "--config", str(path)]
  argv = [*common, "--format", "csv", "--pseudo-obs"]
  assert summary_cli.main([*argv, "--out", str(tmp_path / "obs")]) == 0
  assert _digest(tmp_path / "run") == before
  with pytest.raises(SystemExit):
    summary_cli.main([*argv, "--out", str(tmp_path / "run" / "obs")])
  with pytest.raises(SystemExit):
    summary_cli.main(
      ["s2", "--in", str(tmp_path / "run"), "--pseudo-obs", "--out", "x"]
    )
  assert _digest(tmp_path / "run") == before


@pytest.mark.usefixtures("register_hermetic_backends")
def test_another_studys_run_is_refused(tmp_path: Path) -> None:
  """A run written under another signature must not be read as this study's.

  Its cells may share keys with this study's and differ in what they
  computed, so the truth would be drawn from the wrong configuration; and a
  cell no configuration holds has no seeds to draw it from.
  """
  config = _config()
  _run(config, tmp_path / "run")
  (tmp_path / "run" / "manifest.json").write_text('{"signature": "other"}')
  table = _write(config, [tmp_path / "run"], tmp_path / "obs")
  assert set(table["status"]) == {"fail"}
  assert table["reason"].str.contains("signature").all()
  assert not (tmp_path / "obs" / "cells").exists()
  table = _write(
    replace(config, dims=(4,)), [tmp_path / "run"], tmp_path / "other"
  )
  assert table["reason"].str.contains("no --config").all()


def _flags(command: str, names: tuple[str, ...]) -> list[tuple[str, str]]:
  """The ``(flag, value)`` pairs of ``names`` in a README command."""
  words = command.split()
  return [(word, words[i + 1]) for i, word in enumerate(words) if word in names]


def _commands(study: str) -> list[str]:
  """The README's ``npcc-summary STUDY`` commands, continuations joined."""
  text = README.read_text()
  found: list[str] = []
  for block in text.split("```bash\n")[1:]:
    code = block.split("```", 1)[0].replace("\\\n", " ")
    found.extend(
      line
      for line in code.splitlines()
      if line.startswith(f"npcc-summary {study} ")
    )
  return found


@pytest.mark.parametrize("study", ["s1", "s2"])
def test_the_readmes_pass_reads_the_summarys_cells(study: str) -> None:
  """The README's pass must choose the cells its summary command chooses.

  A rerun folder or a supersede pair added to the summary and not to the
  pass would fit the constant copulas on the superseded copy of a cell.
  """
  commands = _commands(study)
  passes = [c for c in commands if "--pseudo-obs" in c]
  summaries = [c for c in commands if "--pseudo-obs" not in c]
  assert len(passes) == 1
  assert summaries
  names = ("--in", "--supersede", "--adopt", "--config", "--reps")
  assert _flags(passes[0], names) == _flags(summaries[0], names)


_TOML = """
[study]
name = "pseudo"
settings = ["unconditional", "iid"]
d = [3]
n = [60]
reps = 1
backends = ["normal-quantile"]
k_max = 2
test_points = 32
references = ["tll"]
noise_feature_seed = 0

[[study.dgps]]
kind = "gauss"
label = "gauss"
unconditional_params = { fixed_x = { x1 = 0.5 } }

[run]
device = "cpu"
"""
