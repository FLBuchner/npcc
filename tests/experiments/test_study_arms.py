"""Skipping an arm of a cell now and adding it later, on the same margins.

Hermetic: the truth is :mod:`tests.experiments._study_dgp`'s Gaussian law,
and the margins and copulas are fitted by a linear-Gaussian backend that
draws from the global torch generator on every fit, so an arm that started
from another random state than a full run's would show in its numbers.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterator
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import (
  FitControlsRosenblattVinecop,
  RosenblattChaincop,
  RosenblattVinecop,
  registry,
)
from npcc.core.margin import MarginOptions
from npcc.experiments._study import RunConfig, read_table
from npcc.experiments.dgps import sobol_test_points
from npcc.experiments.study import cli, overlay, runner
from npcc.experiments.study.config import (
  DgpSpec,
  ForecastingSpec,
  ReferenceArm,
  StudyConfig,
)
from npcc.experiments.summary import cli as summary_cli
from npcc.experiments.summary.collect import collect, pending_arms
from npcc.experiments.summary.simulation import s1_tables
from tests.conftest import ARForecaster, LinearGaussianBackend
from tests.experiments import _study_dgp

TRUTHS = runner.Truths(
  draw_dgp=_study_dgp.draw_dgp,
  test_points=sobol_test_points,
  draw_series=_study_dgp.draw_series,
)

#: The tables a full run and a run completed by an added arm must hold
#: to the byte; ``timing`` holds seconds and ``arms`` times and devices.
SAME_TABLES = ("cells", "pits", "members", "scores", "pointwise", "points")


class NoisyGaussian(LinearGaussianBackend):
  """A linear-Gaussian fit whose spread moves with the global generator.

  Each fit draws once from torch's global generator, as a backend that
  initializes weights or subsamples without a generator of its own does.
  """

  fits: ClassVar[int] = 0

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    super()._fit_model(x, z)
    NoisyGaussian.fits += 1
    self._sd = self._sd * (1.0 + 0.01 * float(torch.rand(())))


@pytest.fixture
def noisy() -> Iterator[None]:
  """Register ``"noisy-gaussian"`` for a test, its fits counted."""

  def factory(**kwargs: object) -> NoisyGaussian:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return NoisyGaussian(**cast("MarginOptions", margin))

  registry.register_backend("noisy-gaussian", factory)
  NoisyGaussian.fits = 0
  try:
    yield
  finally:
    registry._REGISTRY.pop("noisy-gaussian", None)


@pytest.fixture
def training(monkeypatch: pytest.MonkeyPatch) -> str:
  """Register a vine training, ``folds2``: the copula's two-fold fits."""
  monkeypatch.setitem(runner.TRAININGS, "folds2", {"pit_folds": 2})
  return "folds2"


def _config(**changes: Any) -> StudyConfig:
  base = StudyConfig(
    name="arms",
    settings=("unconditional", "iid"),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("noisy-gaussian",),
    dgps=(
      DgpSpec("gauss", "gauss", unconditional_params={"fixed_x": {"x1": 0.5}}),
    ),
    k_max=2,
    test_points=32,
    test_prefixes=(16,),
    references=("tll",),
    noise_feature_seed=0,
    device="cpu",
  )
  return replace(base, **changes)


def _run(
  config: StudyConfig, out: Path, *, resume: bool = True, **kwargs: Any
) -> dict[str, pd.DataFrame]:
  run = RunConfig(out=out, device="cpu", fmt="csv")
  tables, _ = runner.run_study(
    config, run, resume=resume, truths=TRUTHS, **kwargs
  )
  return tables


def _add(config: StudyConfig, out: Path, *arms: runner.ArmSpec) -> int:
  run = RunConfig(out=out, device="cpu", fmt="csv")
  return runner.add_arms(config, run, arms, truths=TRUTHS)


def _cells(out: Path) -> list[Path]:
  return sorted(p for p in (out / "cells").iterdir() if p.is_dir())


def _assert_same_cells(a: Path, b: Path) -> None:
  """Every cell of ``a`` and ``b`` holds the same bytes in each table."""
  assert [p.name for p in _cells(a)] == [p.name for p in _cells(b)]
  for left, right in zip(_cells(a), _cells(b), strict=True):
    for name in SAME_TABLES:
      mine, theirs = left / f"{name}.csv", right / f"{name}.csv"
      assert mine.read_bytes() == theirs.read_bytes(), (left.name, name)


def _no_margin_fit(*args: object, **kwargs: object) -> None:
  raise AssertionError("an added arm must not fit the margins")


def _other_arms(frame: pd.DataFrame, label: str = "vine") -> pd.DataFrame:
  """The rows of every arm but the ICL ``label`` arm; the TLL vine stays."""
  mine = (frame["decomposition"] == label) & (frame["copula_backend"] != "tll")
  return cast("pd.DataFrame", frame[~mine].reset_index(drop=True))


@pytest.mark.usefixtures("noisy")
def test_a_skipped_arm_leaves_every_other_arm_as_a_full_run_fits_it(
  tmp_path: Path,
) -> None:
  """A cell computed without its vine must hold the full run's other arms.

  The chain, the independence copula and the TLL vine are reported from the
  run that skips the vine and compared with a vine added later. Were the
  chain's numbers to depend on whether the vine ran -- the order of the fits,
  the global random state one leaves the next -- the two would no longer pair.
  """
  config = _config()
  joint = _run(config, tmp_path / "joint")
  skipped = _run(config, tmp_path / "skip", skip=("vine",))
  for name in ("cells", "pits"):
    pd.testing.assert_frame_equal(joint[name], skipped[name])
  for name in ("members", "scores"):
    pd.testing.assert_frame_equal(
      _other_arms(joint[name]), _other_arms(skipped[name])
    )
  assert "tll" in set(skipped["scores"]["copula_backend"])
  icl = skipped["scores"][skipped["scores"]["copula_backend"] != "tll"]
  assert "vine" not in set(icl["decomposition"])
  for a, b in zip(
    _cells(tmp_path / "joint"), _cells(tmp_path / "skip"), strict=True
  ):
    for name in ("points", "copula_data"):
      if name == "points":
        pd.testing.assert_frame_equal(
          pd.read_csv(a / "points.csv"), pd.read_csv(b / "points.csv")
        )
        continue
      mine, theirs = runner.read_copula_data(a), runner.read_copula_data(b)
      assert mine is not None and theirs is not None
      for key in ("u", "x", "u_test", "margin_logs", "rng_cpu"):
        np.testing.assert_array_equal(mine[key], theirs[key])
    pointwise = pd.read_csv(a / "pointwise.csv")
    other = pd.read_csv(b / "pointwise.csv")
    pd.testing.assert_frame_equal(_other_arms(pointwise), other)
  arms = skipped["arms"]
  pending = arms[arms["status"] == "pending"]
  assert set(pending["decomposition"]) == {"vine"}
  assert set(pending["copula_backend"]) == {"noisy-gaussian"}
  assert len(pending) == len(skipped["cells"])


@pytest.mark.usefixtures("noisy")
def test_an_added_arm_is_the_arm_a_full_run_fits(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A vine added to a finished cell must be the vine a full run reports.

  Its members, scores and pointwise ratios must match the full run's to the
  byte, with its rows where the full run puts them; anything else would make
  a cell completed later a different experiment from one computed at once.
  The margins must not be refitted: on a GPU a refit is not reproducible.
  """
  config = _config()
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  monkeypatch.setattr(runner, "_icl_margins", _no_margin_fit)
  assert _add(config, tmp_path / "skip", runner.ArmSpec("vine")) == 2
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")
  for cell in _cells(tmp_path / "skip"):
    arms = pd.read_csv(cell / "arms.csv")
    vine = arms[
      (arms["decomposition"] == "vine") & (arms["copula_backend"] != "tll")
    ]
    assert set(vine["status"]) == {"done"}
    assert vine["added"].all()
    assert vine["device"].iloc[0] == "cpu"
    assert isinstance(vine["finished"].iloc[0], str)
  assert _add(config, tmp_path / "skip", runner.ArmSpec("vine")) == 0


@pytest.mark.usefixtures("noisy")
def test_u_is_stored_as_the_chain_received_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The stored transforms must be, bit for bit, those the chain was fitted on.

  A vine added later is fitted on what is stored; a clamp, a feature
  transform or a cast on the way to the file would fit it on other data than
  the chain saw, and the chain less vine would compare two inputs.
  """
  seen: list[torch.Tensor] = []
  fit = RosenblattChaincop.fit

  def spy(
    self: RosenblattChaincop, data: torch.Tensor, *args: Any, **kw: Any
  ) -> Any:
    seen.append(data.detach().clone())
    return fit(self, data, *args, **kw)

  monkeypatch.setattr(RosenblattChaincop, "fit", spy)
  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(config, tmp_path, skip=("vine",))
  (cell,) = _cells(tmp_path)
  stored = runner.read_copula_data(cell)
  assert stored is not None
  assert stored["u"].dtype == np.float64
  for u in seen:
    np.testing.assert_array_equal(u.numpy(), stored["u"])
  folds = stored["margin_folds"]
  assert folds.shape == stored["u"].shape
  assert set(np.unique(folds)) == set(range(5))
  assert stored["commit"].dtype.kind == "U"


@pytest.mark.usefixtures("noisy")
def test_a_resume_adds_the_pending_arm_and_recomputes_no_cell(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A resume without the skip must add the pending vine, not redo the cell.

  Taking the cell for finished would leave its vine out of every table
  silently; recomputing it would refit the margins, which on a GPU gives
  other numbers than the chain's, and spend the cell's cost again.
  """
  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  joint = _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  again = _run(config, tmp_path / "skip", skip=("vine",))
  assert set(again["arms"]["status"]) == {"done", "pending"}
  monkeypatch.setattr(runner, "_icl_margins", _no_margin_fit)
  resumed = _run(config, tmp_path / "skip")
  assert set(resumed["arms"]["status"]) == {"done"}
  pd.testing.assert_frame_equal(joint["scores"], resumed["scores"])
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")
  fits = NoisyGaussian.fits
  _run(config, tmp_path / "skip")
  assert NoisyGaussian.fits == fits


@pytest.mark.usefixtures("noisy")
def test_an_interrupted_skip_run_and_add_resume_to_the_full_run(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Either step stopped midway must, run again, leave the full run's cells.

  A skip run stopped inside a cell must compute that cell again; an added
  arm stopped after some of its tables are written must leave the arm
  pending, so the next attempt replaces its rows rather than appending a
  second copy beside them.
  """
  config = _config(
    settings=("iid",), references=(), noise_feature_seed=None, reps=2
  )
  _run(config, tmp_path / "joint")
  calls = {"n": 0}
  fit_cell = runner.fit_cell

  def stops(*args: Any, **kwargs: Any) -> runner.FittedCell:
    calls["n"] += 1
    if calls["n"] == 2:
      raise KeyboardInterrupt
    return fit_cell(*args, **kwargs)

  monkeypatch.setattr(runner, "fit_cell", stops)
  with pytest.raises(KeyboardInterrupt):
    _run(config, tmp_path / "skip", skip=("vine",))
  monkeypatch.setattr(runner, "fit_cell", fit_cell)
  _run(config, tmp_path / "skip", skip=("vine",))

  write = runner._write_whole

  def stops_before_the_record(
    frame: pd.DataFrame, base: Path, fmt: str
  ) -> None:
    if base.name == "arms":
      raise KeyboardInterrupt
    write(frame, base, fmt)

  monkeypatch.setattr(runner, "_write_whole", stops_before_the_record)
  with pytest.raises(KeyboardInterrupt):
    _add(config, tmp_path / "skip", runner.ArmSpec("vine"))
  monkeypatch.setattr(runner, "_write_whole", write)
  (first,) = [c for c in _cells(tmp_path / "skip") if c.name.endswith("r0")]
  assert runner.pending_arms(tmp_path / "skip", first.name, "csv") == ["vine"]
  assert _add(config, tmp_path / "skip", runner.ArmSpec("vine")) == 2
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")


@pytest.mark.usefixtures("noisy")
def test_two_trainings_of_a_vine_start_from_one_random_state(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: str
) -> None:
  """Every vine training of a cell must start from the state the margins left.

  Two trainings compared on one cell pair their backends' randomness only if
  both start from the same state; a vine started from whatever the last arm
  left would differ from its sibling by the order they were added in.
  """
  starts: list[torch.Tensor] = []
  fit = RosenblattVinecop.fit

  def spy(self: RosenblattVinecop, *args: Any, **kw: Any) -> Any:
    starts.append(torch.get_rng_state())
    return fit(self, *args, **kw)

  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(config, tmp_path / "joint")
  joint_start = len(starts)
  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  _run(config, tmp_path / "skip", skip=("vine",))
  assert len(starts) == joint_start == 0
  _add(config, tmp_path / "skip", runner.ArmSpec("vine", training))
  _add(config, tmp_path / "skip", runner.ArmSpec("vine"))
  (cell,) = _cells(tmp_path / "skip")
  stored = runner.read_copula_data(cell)
  assert stored is not None
  k = config.k_max
  variant, own = starts[0], starts[k]
  assert torch.equal(variant, own)
  assert torch.equal(own, torch.from_numpy(stored["rng_cpu"]))
  label = f"vine-{training}"
  for name in ("members", "scores", "pointwise", "timing", "arms"):
    frame = pd.read_csv(cell / f"{name}.csv")
    assert label in set(frame["decomposition"]), name
  arms = pd.read_csv(cell / "arms.csv")
  mine = arms[arms["decomposition"] == label]
  assert set(mine["training"]) == {training}
  assert mine["arm_key"].iloc[0] == runner.ArmSpec("vine", training).key
  assert mine["arm_key"].iloc[0] != runner.ArmSpec("vine").key
  # The study's own vine is the full run's, whatever was added before it.
  scores = pd.read_csv(cell / "scores.csv")
  joint = pd.read_csv(_cells(tmp_path / "joint")[0] / "scores.csv")
  pd.testing.assert_frame_equal(
    scores[scores["decomposition"] != label].reset_index(drop=True), joint
  )


@pytest.mark.usefixtures("noisy")
def test_a_variant_with_its_own_h_folds_leaves_u_and_the_chain_alone(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: str
) -> None:
  """A vine trained over other folds must not touch what the chain saw.

  The variant overrides the copula's fold count, which partitions the
  pseudo-observations its higher trees train on; the margins' transforms
  keep their own five folds. Were the override to reach the stored
  transforms or the chain's rows, chain less vine would compare a chain
  that moved with the vine.
  """
  folds: list[int] = []
  fit = RosenblattVinecop.fit

  def spy(
    self: RosenblattVinecop, data: torch.Tensor, controls: Any, **kw: Any
  ) -> Any:
    folds.append(controls.pit_folds)
    return fit(self, data, controls, **kw)

  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  (cell,) = _cells(tmp_path / "skip")
  before = {
    name: (cell / name).read_bytes()
    for name in (runner.COPULA_DATA, "points.csv", "cells.csv", "pits.csv")
  }
  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  run = RunConfig(out=tmp_path / "skip", device="cpu", fmt="csv")
  variant = runner.ArmSpec("vine", training)
  runner.add_arms(config, run, [variant], skip=("vine",), truths=TRUTHS)
  assert set(folds) == {2}
  for name, content in before.items():
    assert (cell / name).read_bytes() == content, name
  stored = runner.read_copula_data(cell)
  assert stored is not None
  assert set(np.unique(stored["margin_folds"])) == set(range(5))
  (joint,) = _cells(tmp_path / "joint")
  for name in ("members", "scores", "pointwise"):
    mine = pd.read_csv(cell / f"{name}.csv")
    theirs = pd.read_csv(joint / f"{name}.csv")
    for frame in (mine, theirs):
      frame.drop(frame.index[frame["decomposition"] != "chain"], inplace=True)
    assert mine.to_csv(index=False) == theirs.to_csv(index=False), name
  arms = pd.read_csv(cell / "arms.csv")
  mine = arms[arms["decomposition"] == f"vine-{training}"]
  assert set(mine["settings"]) == {'{"pit_folds": 2}'}


@pytest.mark.usefixtures("noisy")
def test_a_studys_training_fits_the_arm_an_added_training_would(
  tmp_path: Path, training: str
) -> None:
  """A vine trained in a full run must be the vine added later with it.

  S5 fits the adopted training beside the chain in one process, so both
  arms are timed after the margins have loaded the model. Its rows must be
  the ones an arm added with that training holds, under the same label;
  otherwise the cost study would time an arm the accuracy studies never
  scored.
  """
  config = _config(trainings={"vine": training})
  label = f"vine-{training}"
  tables = _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  assert _add(config, tmp_path / "skip") == 2
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")
  members = tables["members"]
  mixtures = set(
    members.loc[members["copula_backend"] != "tll", "decomposition"]
  )
  assert label in mixtures
  assert "vine" not in mixtures
  timing = tables["timing"]
  fits = timing[timing["step"] == "copula_fit"]
  assert {"chain", label} <= set(fits["decomposition"])
  for cell in _cells(tmp_path / "joint"):
    arms = pd.read_csv(cell / "arms.csv")
    mine = arms[arms["decomposition"] == label]
    assert set(mine["status"]) == {"done"}
    assert not mine["added"].any()
  with pytest.raises(ValueError, match="training must be one of"):
    _run(replace(config, trainings={"vine": "folds3"}), tmp_path / "bad")


@pytest.mark.usefixtures("noisy")
def test_a_studys_output_is_read_off_the_one_fit_of_its_arm(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: str
) -> None:
  """A study's output must come from its arm's fit, as an added one does.

  S5 writes the vine's one-direction density in the run that fits the vine.
  A second fit for it would double the vine's time in the cost study, and
  an output that differed from one added later with its arm would pair
  S5's vine with another estimator than S1's. A vine skipped in such a
  study is pending with its output, and a resume adds both from one fit.
  """
  config = _config(trainings={"vine": training}, outputs={"vine": ("onedir",)})
  label = f"vine-{training}"
  fits: list[int] = []
  fit = RosenblattVinecop.fit

  def spy(self: RosenblattVinecop, *args: Any, **kw: Any) -> Any:
    fits.append(1)
    return fit(self, *args, **kw)

  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  tables = _run(config, tmp_path / "joint")
  cells = len(tables["cells"])
  # k_max members in each cell, each fitted once for the arm and its output.
  assert len(fits) == cells * config.k_max
  _run(config, tmp_path / "skip", skip=("vine",))
  for cell in _cells(tmp_path / "skip"):
    pending = runner.pending_arms(tmp_path / "skip", cell.name, "csv")
    assert pending == [label, f"{label}-onedir"]
  fits.clear()
  _run(config, tmp_path / "skip")
  assert len(fits) == cells * config.k_max
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")
  for cell in _cells(tmp_path / "joint"):
    arms = _rows(cell, "arms", {label, f"{label}-onedir"})
    assert set(arms["status"]) == {"done"}
    assert arms["arm_key"].nunique() == 2
    timing = pd.read_csv(cell / "timing.csv")
    assert f"{label}-onedir" not in set(timing["decomposition"])
    vine = _rows(cell, "pointwise", {label})
    out = _rows(cell, "pointwise", {f"{label}-onedir"})
    assert len(out) == len(vine)
    assert not np.allclose(out["copula_log_ratio"], vine["copula_log_ratio"])


@pytest.mark.usefixtures("noisy")
def test_a_training_by_d_fits_each_cells_vine_with_its_ds_training(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: str
) -> None:
  """Each cell's vine must be fitted, and labeled, with its own d's training.

  S5 fits twenty folds at d = 20 and ten below. A cell given the other
  d's training would time a vine the accuracy studies never scored at that
  d, and a label that did not follow the training would pair it with the
  wrong arm in every summary.
  """
  monkeypatch.setitem(runner.TRAININGS, "folds3", {"pit_folds": 3})
  folds: list[tuple[int, int]] = []
  fit = RosenblattVinecop.fit

  def spy(
    self: RosenblattVinecop, data: torch.Tensor, controls: Any, **kw: Any
  ) -> Any:
    folds.append((data.shape[1], controls.pit_folds))
    return fit(self, data, controls, **kw)

  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  config = _config(
    settings=("iid",),
    dims=(3, 4),
    references=(),
    noise_feature_seed=None,
    trainings={"vine": {"default": training, "4": "folds3"}},
  )
  tables = _run(config, tmp_path / "out")
  members = tables["members"].drop_duplicates(["cell", "decomposition"])
  cells = tables["cells"].set_index("cell")["d"]
  arms = {
    (int(cells[cell]), str(g))
    for cell, g in zip(members["cell"], members["decomposition"], strict=True)
  }
  assert arms == {
    (3, "chain"),
    (3, "vine-folds2"),
    (4, "chain"),
    (4, "vine-folds3"),
  }
  assert set(folds) == {(3, 2), (4, 3)}


@pytest.mark.parametrize(("name", "folds"), [("folds10", 10), ("folds20", 20)])
def test_a_fold_training_overrides_the_copula_folds_alone(
  name: str, folds: int
) -> None:
  """A fold training must change the h-functions' folds and nothing else.

  Its arm is compared with the study's vine on the same margins, so any
  other setting it carried would be credited to the folds; and a setting no
  vine control has would reach no estimator at all.
  """
  assert runner.TRAININGS[name] == {"pit_folds": folds}
  names = {f.name for f in fields(FitControlsRosenblattVinecop)}
  for settings in runner.TRAININGS.values():
    assert set(settings) <= names


@pytest.mark.usefixtures("noisy")
def test_an_arm_retrained_under_its_old_name_is_refused(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: str
) -> None:
  """A training whose settings changed must not pass for the arm fitted before.

  Its rows would carry the same label as the old arm's, and a table would
  mix two trainings under one name.
  """
  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(config, tmp_path, skip=("vine",))
  _add(config, tmp_path, runner.ArmSpec("vine", training))
  monkeypatch.setitem(runner.TRAININGS, training, {"pit_folds": 3})
  with pytest.raises(ValueError, match="Name the new training differently"):
    _add(config, tmp_path, runner.ArmSpec("vine", training))


def test_an_arm_names_a_decomposition_and_a_registered_training(
  training: str,
) -> None:
  """An arm a study cannot fit must be refused when it is named.

  A misspelled decomposition or training would otherwise reach every cell
  and fail there, or, worse, be added under a label no table expects.
  """
  assert runner.parse_arm("vine") == runner.ArmSpec("vine")
  assert runner.parse_arm(f"vine:{training}").label == f"vine-{training}"
  assert runner.ArmSpec.from_label(f"vine-{training}").training == training
  with pytest.raises(ValueError, match="decomposition must be one of"):
    runner.parse_arm("tree")
  with pytest.raises(ValueError, match="training must be one of"):
    runner.parse_arm("vine:ranks")


@pytest.mark.usefixtures("noisy")
def test_the_signature_holds_with_or_without_a_skip(tmp_path: Path) -> None:
  """A skip is a run-time option: it must not change the study's signature.

  Were it part of the signature, a resume without the skip -- the run that
  adds the pending arms -- would refuse the checkpoint the skip run wrote.
  """
  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(config, tmp_path, skip=("vine",))
  manifest = (tmp_path / "manifest.json").read_text()
  assert config.signature(317) in manifest
  _run(config, tmp_path)
  assert (tmp_path / "manifest.json").read_text() == manifest


@pytest.mark.usefixtures("noisy")
def test_the_summaries_report_a_pending_vine_and_no_difference_with_it(
  tmp_path: Path, training: str
) -> None:
  """A pending vine must be reported pending, never read as missing or zero.

  The chain less vine of a cell without its vine would otherwise read as a
  zero, or the cell drop out of the comparison unremarked. An arm of another
  training must stay out of the tables unless asked for by its label.
  """
  config = _config(
    settings=("iid",),
    references=(),
    noise_feature_seed=None,
    reps=2,
    reference=ReferenceArm("noisy-gaussian", "vine"),
  )
  out = tmp_path / "run"
  _run(config, out, reps=(0,))
  _run(config, out, reps=(1,), skip=("vine",))
  tables = _run(config, out, skip=("vine",))
  summary = runner.summarize_study(tables, config, out=out, fmt="csv")
  chain = summary["scores_summary"]
  chain = chain[chain["decomposition"] == "chain"]
  assert set(chain["ref_pending"]) == {1}
  assert set(chain["reps"]) == {2}
  pending = summary["pending_arms"]
  assert set(pending["decomposition"]) == {"vine"}
  assert set(pending["pending"]) == {1}

  collected = collect([out], fmt="csv")
  waiting = pending_arms(collected)
  assert list(waiting["rep"]) == [1]
  s1b = s1_tables(collected)["table_s1b_stored_vine"]
  assert set(s1b["units"]) == {1}

  written = tmp_path / "summary"
  assert (
    summary_cli.main(
      [
        "s1",
        "--in",
        str(out),
        "--out",
        str(written),
        "--format",
        "csv",
        "--include-incomplete-d",
      ]
    )
    == 0
  )
  listed = pd.read_csv(written / "pending_arms.csv")
  assert list(listed["rep"]) == [1]

  run = RunConfig(out=out, device="cpu", fmt="csv")
  variant = runner.ArmSpec("vine", training)
  runner.add_arms(config, run, [variant], skip=("vine",), truths=TRUTHS)
  plain = collect([out], fmt="csv")
  assert variant.label not in set(plain.tables["scores"]["decomposition"])
  assert list(pending_arms(plain)["rep"]) == [1]
  asked = collect([out], fmt="csv", arms=[variant.label])
  assert variant.label in set(asked.tables["scores"]["decomposition"])


@pytest.mark.usefixtures("noisy")
def test_the_cli_skips_lists_and_adds_an_arm(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
) -> None:
  """``--skip-arms`` and ``--add-arm`` must reach the runner as documented.

  A flag that parsed but did not reach the runner would compute full cells,
  or add nothing, and report success either way.
  """
  monkeypatch.setattr(
    cli, "run_study", partial(runner.run_study, truths=TRUTHS)
  )
  monkeypatch.setattr(cli, "add_arms", partial(runner.add_arms, truths=TRUTHS))
  monkeypatch.setattr(
    cli, "resolve_cells", partial(runner.resolve_cells, truths=TRUTHS)
  )
  path = tmp_path / "study.toml"
  path.write_text(_TOML)
  out = tmp_path / "out"
  common = ["--config", str(path), "--out", str(out), "--format", "csv"]
  assert cli.main([*common, "--skip-arms", "vine"]) == 0
  assert cli.main([*common, "--list-cells"]) == 0
  assert capsys.readouterr().out.rstrip().endswith("partial:vine")
  assert cli.main([*common, "--add-arm", "vine"]) == 0
  assert cli.main([*common, "--list-cells"]) == 0
  assert capsys.readouterr().out.rstrip().endswith("\tdone")
  assert cli.main([*common, "--resume"]) == 0
  scores = pd.read_csv(out / "scores.csv")
  assert "vine" in set(scores["decomposition"])
  with pytest.raises(SystemExit):
    cli.main([*common, "--skip-arms", "tree"])


_TOML = """
[study]
name = "arms-cli"
settings = ["iid"]
d = [3]
n = [60]
reps = 1
backends = ["noisy-gaussian"]
k_max = 2
test_points = 32

[[study.dgps]]
kind = "gauss"
label = "gauss"

[run]
device = "cpu"
"""


class _Forecaster(ARForecaster):
  """Forecasts ``Normal(0, 1)``, its spread moved by the global generator."""

  phi = 0.0
  beta = 0.0

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    self.sigma = 1.0 + 0.01 * float(torch.rand(()))
    return super()._forecast_windows(targets, features, queries)


@pytest.fixture
def forecasters(register_ar_forecaster: None) -> Iterator[None]:
  """Register ``"noisy-forecaster"`` beside ``"ar-forecaster"``."""
  registry.register_backend(
    "noisy-forecaster",
    _Forecaster,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )
  try:
    yield
  finally:
    registry._REGISTRY.pop("noisy-forecaster", None)


@pytest.mark.usefixtures("forecasters")
def test_a_forecasting_cell_takes_the_same_route(tmp_path: Path) -> None:
  """A forecasting cell's vine, skipped and added, must be the full run's.

  Its transforms span the whole series, warm-up rows missing, and its test
  steps are read off the fit's own forecasts; storing only the training
  part, or reading the test steps from another row, would score another
  vine than the full run's.
  """
  config = StudyConfig(
    name="arms-s3",
    settings=("forecasting",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("ar-forecaster",),
    copula_backends=("noisy-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    k_max=2,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=20),
    device="cpu",
  )
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  (cell,) = _cells(tmp_path / "skip")
  stored = runner.read_copula_data(cell)
  assert stored is not None
  assert np.isnan(stored["u"]).any()
  assert stored["test_rows"].tolist() == list(range(60, 80))
  assert _add(config, tmp_path / "skip", runner.ArmSpec("vine")) == 1
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")


@pytest.mark.usefixtures("noisy")
def test_an_added_recal_arm_is_the_one_a_full_run_fits(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Recalibrated independence, skipped and added, must be the full run's.

  It is added from the stored transforms to cells computed without it; were
  it to start from another random state, or its rows to land elsewhere, a
  cell completed later would hold another arm. Its member has neither an
  order nor a structure, and the summaries must read it as one of the
  study's own arms rather than drop it as another training's.
  """
  config = _config(
    settings=("iid",),
    references=(),
    noise_feature_seed=None,
    decompositions=("chain", "vine", "recal"),
  )
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("recal",))
  monkeypatch.setattr(runner, "_icl_margins", _no_margin_fit)
  assert _add(config, tmp_path / "skip", runner.ArmSpec("recal")) == 1
  _assert_same_cells(tmp_path / "joint", tmp_path / "skip")
  (cell,) = _cells(tmp_path / "skip")
  members = pd.read_csv(cell / "members.csv")
  recal = members[members["decomposition"] == "recal"]
  assert len(recal) == 1
  assert recal[["order", "structure"]].isna().all(axis=None)
  scores = collect([tmp_path / "skip"], fmt="csv").tables["scores"]
  assert "recal" in set(scores["decomposition"])


@pytest.mark.usefixtures("forecasters")
def test_recal_is_added_to_cells_computed_with_no_mixture_arm(
  tmp_path: Path,
) -> None:
  """Margins alone, then recalibrated independence, must pair with a full run.

  Recalibrated independence is added to a forecasting study by computing its
  cells with every mixture arm skipped and adding the new arm after. The
  margins and the independence copula of such a run must be the full run's,
  or the new arm would be compared with the others on other margins; the
  skipped arms must stay pending rather than be fitted by the addition.
  """
  config = StudyConfig(
    name="arms-recal",
    settings=("forecasting",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("ar-forecaster",),
    copula_backends=("noisy-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    k_max=2,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=20),
    device="cpu",
  )
  skip = ("chain", "vine")
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=skip)
  run = RunConfig(out=tmp_path / "skip", device="cpu", fmt="csv")
  added = runner.add_arms(
    config, run, [runner.ArmSpec("recal")], skip=skip, truths=TRUTHS
  )
  assert added == 1
  (full,) = _cells(tmp_path / "joint")
  (cell,) = _cells(tmp_path / "skip")
  for name in ("points", "pits"):
    pd.testing.assert_frame_equal(
      pd.read_csv(full / f"{name}.csv"), pd.read_csv(cell / f"{name}.csv")
    )
  scores = pd.read_csv(cell / "scores.csv")
  assert set(scores["decomposition"]) == {"independence", "recal"}
  assert np.isfinite(scores["value"]).all()
  full_scores = pd.read_csv(full / "scores.csv")
  by = ["k", "metric", "n_test"]
  mine = scores[scores["decomposition"] == "independence"].sort_values(by)
  theirs = full_scores[full_scores["decomposition"] == "independence"]
  np.testing.assert_array_equal(
    mine["value"].to_numpy(), theirs.sort_values(by)["value"].to_numpy()
  )
  arms = pd.read_csv(cell / "arms.csv")
  pending = arms[arms["status"] == "pending"]
  assert set(pending["decomposition"]) == set(skip)


def _unstored(config: StudyConfig, tmp_path: Path) -> tuple[Path, Path]:
  """Two copies of a run whose vine and recal are skipped, one unstored.

  The second has lost its cells' stored margins, as a cell computed before
  arms could be added never had them.
  """
  _run(config, tmp_path / "stored", skip=("vine", "recal"))
  shutil.copytree(tmp_path / "stored", tmp_path / "unstored")
  for cell in _cells(tmp_path / "unstored"):
    (cell / runner.COPULA_DATA).unlink()
  return tmp_path / "stored", tmp_path / "unstored"


def _recal_config() -> StudyConfig:
  return _config(
    settings=("iid",),
    references=(),
    noise_feature_seed=None,
    decompositions=("chain", "vine"),
  )


@pytest.mark.usefixtures("noisy")
def test_an_arm_is_refused_a_cell_without_stored_margins(
  tmp_path: Path,
) -> None:
  """A cell that stored no margins must stop the call, not be passed over.

  Passed over with a log line, it would leave the arm missing from cells a
  summary then reads as complete; refused, the call says which cell and
  which flag fits its margins again. Nothing may be written first.
  """
  config = _recal_config()
  _, unstored = _unstored(config, tmp_path)
  before = pd.read_csv(_cells(unstored)[0] / "arms.csv")
  with pytest.raises(ValueError, match="refit-margins"):
    _add(config, unstored, runner.ArmSpec("recal"))
  after = pd.read_csv(_cells(unstored)[0] / "arms.csv")
  pd.testing.assert_frame_equal(before, after)


@pytest.mark.usefixtures("noisy")
def test_an_arm_on_refitted_margins_is_the_arm_on_stored_ones(
  tmp_path: Path,
) -> None:
  """Where a refit reproduces the margins, the arm must be the stored one's.

  On the CPU a refit from the cell's seeds is exact, so an arm fitted on it
  must match, to the byte, the arm fitted on the stored margins: from the
  same transforms and the same random state. The cell must say its margins
  were refit, and keep both margins' log densities side by side.
  """
  config = _recal_config()
  stored, unstored = _unstored(config, tmp_path)
  spec = runner.ArmSpec("recal")
  for out, refit in ((stored, False), (unstored, True)):
    run = RunConfig(out=out, device="cpu", fmt="csv")
    added = runner.add_arms(
      config, run, [spec], skip=("vine",), truths=TRUTHS, refit_margins=refit
    )
    assert added == 1
  (left,) = _cells(stored)
  (right,) = _cells(unstored)
  for name in ("scores", "pointwise", "members"):
    pd.testing.assert_frame_equal(
      pd.read_csv(left / f"{name}.csv"), pd.read_csv(right / f"{name}.csv")
    )
  arms = pd.read_csv(right / "arms.csv").set_index("decomposition")
  assert arms.loc["recal", "margins"] == "refit"
  assert arms.loc["chain", "margins"] == "fitted"
  assert (
    pd.read_csv(left / "arms.csv")
    .set_index("decomposition")
    .loc["recal", "margins"]
    == "stored"
  )
  refit = pd.read_csv(right / f"{runner.MARGIN_REFIT}.csv")
  for j in range(config.dims[0]):
    np.testing.assert_array_equal(
      refit[f"margin_logpdf_{j}"], refit[f"refit_margin_logpdf_{j}"]
    )


@pytest.mark.usefixtures("noisy")
def test_a_refit_is_checked_on_the_summed_margins_where_cells_hold_no_other(
  tmp_path: Path,
) -> None:
  """A cell that stored the margins' joint log density alone must be refit.

  Cells written before the per-margin columns hold ``margin_logpdf`` and
  nothing per variable; looking for the per-margin columns alone, the check
  stops every such cell with a lookup error, although the summed move it
  bounds needs only the sum. The arm must be added, with the stored and
  refitted sums side by side.
  """
  config = _recal_config()
  _, unstored = _unstored(config, tmp_path)
  (cell,) = _cells(unstored)
  points = pd.read_csv(cell / "points.csv")
  per_margin = [c for c in points.columns if c.startswith("margin_logpdf_")]
  assert per_margin
  points.drop(columns=per_margin).to_csv(cell / "points.csv", index=False)
  run = RunConfig(out=unstored, device="cpu", fmt="csv")
  added = runner.add_arms(
    config,
    run,
    [runner.ArmSpec("recal")],
    skip=("vine",),
    truths=TRUTHS,
    refit_margins=True,
  )
  assert added == 1
  refit = pd.read_csv(cell / f"{runner.MARGIN_REFIT}.csv")
  assert list(refit.columns) == [
    "test_index",
    "margin_logpdf",
    "refit_margin_logpdf",
  ]
  np.testing.assert_allclose(
    refit["margin_logpdf"], refit["refit_margin_logpdf"], rtol=0, atol=1e-12
  )
  arms = pd.read_csv(cell / "arms.csv").set_index("decomposition")
  assert arms.loc["recal", "margins"] == "refit"


@pytest.mark.usefixtures("noisy")
def test_a_refit_that_moves_the_margins_is_refused(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Refitted margins whose KL moved must not carry an arm.

  On a GPU a refit is not the stored fit; past the tolerance the new arm
  would be compared with the cell's others on other margins. The cell must
  be refused with the move named, its log densities kept for a look.
  """
  config = _recal_config()
  _, unstored = _unstored(config, tmp_path)
  fit = runner._fit_margins

  def moved(*args: Any, **kwargs: Any) -> runner.FittedCell:
    fitted = fit(*args, **kwargs)
    fitted.margin_logs = fitted.margin_logs - 2 * runner.REFIT_TOLERANCE
    return fitted

  monkeypatch.setattr(runner, "_fit_margins", moved)
  run = RunConfig(out=unstored, device="cpu", fmt="csv")
  with pytest.raises(ValueError, match="summed KL is within"):
    runner.add_arms(
      config,
      run,
      [runner.ArmSpec("recal")],
      skip=("vine",),
      truths=TRUTHS,
      refit_margins=True,
    )
  (cell,) = _cells(unstored)
  assert "recal" not in set(pd.read_csv(cell / "arms.csv")["decomposition"])
  assert (cell / f"{runner.MARGIN_REFIT}.csv").exists()


@pytest.mark.usefixtures("noisy")
def test_an_arm_added_to_an_older_cell_keeps_its_rows_whole(
  tmp_path: Path,
) -> None:
  """Rows of an older cell must keep the cell's axes and say their margins.

  A cell written before the ``arms`` table existed has its arms read off its
  ``scores``; read off the labels alone, its rows lose the cell's key and
  axes once an added arm's rows are written beside them, and no summary can
  place them. A table written before the ``margins`` column must read its
  arms as fitted with the cell, or as stored where added, rather than blank.
  """
  config = _recal_config()
  stored, unstored = _unstored(config, tmp_path)
  (cell,) = _cells(unstored)
  (cell / "arms.csv").unlink()
  run = RunConfig(out=unstored, device="cpu", fmt="csv")
  spec = runner.ArmSpec("recal")
  runner.add_arms(config, run, [spec], truths=TRUTHS, refit_margins=True)
  arms = pd.read_csv(cell / "arms.csv").set_index("decomposition")
  assert arms["cell"].eq(cell.name).all()
  assert arms["d"].eq(config.dims[0]).all()
  assert arms.loc["chain", "margins"] == "fitted"
  assert arms.loc["recal", "margins"] == "refit"

  (older,) = _cells(stored)
  frame = pd.read_csv(older / "arms.csv").drop(columns="margins")
  frame.to_csv(older / "arms.csv", index=False)
  run = RunConfig(out=stored, device="cpu", fmt="csv")
  runner.add_arms(config, run, [spec], skip=("vine",), truths=TRUTHS)
  arms = pd.read_csv(older / "arms.csv").set_index("decomposition")
  assert arms.loc["chain", "margins"] == "fitted"
  assert arms.loc["recal", "margins"] == "stored"
  assert pd.isna(arms.loc["vine", "margins"])


def _rows(cell: Path, name: str, labels: set[str]) -> pd.DataFrame:
  """A cell table's rows of the ICL arms ``labels``, the TLL vine left out."""
  frame = pd.read_csv(cell / f"{name}.csv")
  mine = frame["decomposition"].isin(labels) & (
    frame["copula_backend"] != "tll"
  )
  return cast("pd.DataFrame", frame[mine].reset_index(drop=True))


def test_an_output_label_reads_its_arm_and_keeps_the_arms_key() -> None:
  """An output must name its arm, parse back, and leave every old key alone.

  The arms table keys a finished arm by its label and settings; were the
  output to change the key of the arm it reads, every finished vine would
  read as fitted with other settings and its cell would refuse new arms.
  """
  onedir = runner.ArmSpec("vine", "folds10", "onedir")
  assert onedir.label == "vine-folds10-onedir"
  assert onedir.fitted == runner.ArmSpec("vine", "folds10")
  assert runner.ArmSpec.from_label("vine-folds10-onedir") == onedir
  assert runner.ArmSpec.from_label("vine-onedir") == runner.ArmSpec(
    "vine", output="onedir"
  )
  assert runner.ArmSpec.from_label("vine-folds10") == onedir.fitted
  assert runner.parse_arm("vine:folds10:onedir") == onedir
  assert runner.parse_arm("vine:onedir") == runner.ArmSpec(
    "vine", None, "onedir"
  )
  assert onedir.key != onedir.fitted.key
  old = {
    "decomposition": "vine",
    "training": "folds10",
    "settings": {"pit_folds": 10},
  }
  digest = hashlib.sha256(json.dumps(old, sort_keys=True).encode())
  assert onedir.fitted.key == digest.hexdigest()[:16]
  with pytest.raises(ValueError, match="reads a vine"):
    runner.ArmSpec("chain", output="onedir")
  with pytest.raises(ValueError, match="refit"):
    runner.parse_arm("vine:folds10:refit")
  with pytest.raises(ValueError, match="must read"):
    runner.parse_arm("vine:folds10:folds20:onedir")


@pytest.mark.usefixtures("noisy")
def test_a_vine_added_with_its_output_is_fitted_once_and_left_as_it_was(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The one-direction output must leave the vine's rows bit for bit.

  A vine added with its output is compared, to the byte, with the vine a
  full run fits without one: an output that moved the averaged values would
  unpair the cells scored with it from those scored before. Both arms must
  come from one fit, or the output would double the vine's cost and
  describe another fit than the vine's.
  """
  config = _config()
  _run(config, tmp_path / "joint")
  _run(config, tmp_path / "skip", skip=("vine",))
  fits: list[int] = []
  fit = RosenblattVinecop.fit

  def spy(self: RosenblattVinecop, *args: Any, **kw: Any) -> Any:
    fits.append(1)
    return fit(self, *args, **kw)

  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  onedir = runner.ArmSpec("vine", output="onedir")
  assert _add(config, tmp_path / "skip", runner.ArmSpec("vine"), onedir) == 4
  # k_max members in each of the two cells, each fitted once.
  assert len(fits) == 2 * config.k_max
  for joint, cell in zip(
    _cells(tmp_path / "joint"), _cells(tmp_path / "skip"), strict=True
  ):
    for name in SAME_TABLES:
      frame = pd.read_csv(cell / f"{name}.csv")
      if "decomposition" in frame.columns:
        frame = frame[frame["decomposition"] != "vine-onedir"]
      mine = frame.to_csv(index=False)
      assert mine == pd.read_csv(joint / f"{name}.csv").to_csv(index=False)
    vine = _rows(cell, "pointwise", {"vine"})
    out = _rows(cell, "pointwise", {"vine-onedir"})
    assert len(out) == len(vine)
    assert not np.allclose(out["copula_log_ratio"], vine["copula_log_ratio"])
    arms = _rows(cell, "arms", {"vine", "vine-onedir"})
    assert set(arms["status"]) == {"done"}
    assert arms["arm_key"].nunique() == 2
    members = _rows(cell, "members", {"vine", "vine-onedir"})
    by_arm = members.groupby("decomposition")["structure"].apply(list)
    assert by_arm["vine"] == by_arm["vine-onedir"]
  assert _add(config, tmp_path / "skip", onedir) == 0


@pytest.mark.usefixtures("noisy")
def test_an_output_added_to_a_finished_vine_rebuilds_it_beside_the_stored(
  tmp_path: Path,
) -> None:
  """A rebuild must leave the stored vine whole and record how far it moved.

  Fitted copulas are not stored, so an output added to a finished vine
  rebuilds it. The stored rows must not be touched, the rebuild's averaged
  values must be written beside them under their own label so the two
  densities come from one fit, and the rebuild must be checked against the
  stored vine, here, on one device, to the bit. The study's signature must
  not change.
  """
  config = _config()
  out = tmp_path / "joint"
  _run(config, out)
  manifest = (out / "manifest.json").read_bytes()
  labels = {"vine"}
  before = {
    (cell.name, name): _rows(cell, name, labels)
    for cell in _cells(out)
    for name in ("members", "scores", "pointwise", "timing", "arms")
  }
  onedir = runner.ArmSpec("vine", output="onedir")
  assert _add(config, out, onedir) == 4
  assert (out / "manifest.json").read_bytes() == manifest
  for cell in _cells(out):
    for name in ("members", "scores", "pointwise", "timing", "arms"):
      stored = before[(cell.name, name)]
      now = _rows(cell, name, labels)[stored.columns]
      pd.testing.assert_frame_equal(now, stored)
    vine = _rows(cell, "pointwise", {"vine"})
    refit = _rows(cell, "pointwise", {"vine-refit"})
    for column in ("log_ratio", "copula_log_ratio"):
      np.testing.assert_array_equal(refit[column], vine[column])
    arms = _rows(cell, "arms", {"vine-onedir", "vine-refit"})
    assert set(arms["decomposition"]) == {"vine-onedir", "vine-refit"}
    assert set(arms["rebuild_of"]) == {"vine"}
    assert set(arms["rebuild_check"]) == {"pass"}
    assert (arms["rebuild_joint_mean_diff"] == 0.0).all()
    assert (arms["rebuild_max_abs_diff"] == 0.0).all()
    timing = _rows(cell, "timing", {"vine-refit", "vine-onedir"})
    fitted = timing[timing["step"] == "copula_fit"]
    assert set(fitted["decomposition"]) == {"vine-refit"}
  assert _add(config, out, onedir) == 0


@pytest.mark.usefixtures("noisy")
def test_a_rebuild_beyond_the_tolerance_is_written_and_marked_failed(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """A rebuild that moved must still be written, marked failed and warned of.

  The summaries decide what a failed rebuild is worth; refusing it would
  lose the output, and writing it unmarked would let a moved rebuild pass
  for the stored vine's fit.
  """
  config = _config(settings=("iid",), references=(), noise_feature_seed=None)
  out = tmp_path / "out"
  _run(config, out)
  monkeypatch.setattr(runner, "REBUILD_TOLERANCE", -1.0)
  with caplog.at_level("WARNING", logger="npcc.experiments.study.runner"):
    assert _add(config, out, runner.ArmSpec("vine", output="onedir")) == 2
  (cell,) = _cells(out)
  arms = _rows(cell, "arms", {"vine-onedir", "vine-refit"})
  assert set(arms["rebuild_check"]) == {"fail"}
  assert "REBUILD CHECK FAILED" in caplog.text


_EMPTY_TOML = """
[study]
name = "arms-empty"
settings = ["iid"]
d = [3]
n = [60]
reps = 1
backends = ["noisy-gaussian"]
decompositions = ["vine"]
independence = false
k_max = 2
test_points = 32
test_prefixes = [16]

[[study.dgps]]
kind = "gauss"
label = "gauss"

[run]
device = "cpu"
"""


@pytest.mark.usefixtures("noisy")
@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_a_cell_whose_every_arm_is_skipped_is_finished_and_summarized(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
  fmt: str,
) -> None:
  """A cell left with no arm to fit must finish, its tables written.

  Skipping a study's only decomposition with the independence copula off,
  as a margins-first pass of the simplified-vine study does, leaves a cell
  no arm. Building its ``pointwise`` table must not then raise before the
  cell is finished, or no arm can ever be added to it: its margins must be
  stored, its ``pointwise`` table must hold the columns an arm's rows have,
  typed as theirs where the format keeps types, and the run's tables, its
  summaries and the collection of its cells must take a cell with no score.
  """
  monkeypatch.setattr(
    cli, "run_study", partial(runner.run_study, truths=TRUTHS)
  )
  monkeypatch.setattr(
    cli, "resolve_cells", partial(runner.resolve_cells, truths=TRUTHS)
  )
  path = tmp_path / "study.toml"
  path.write_text(_EMPTY_TOML)
  out = tmp_path / "out"
  common = ["--config", str(path), "--out", str(out), "--format", fmt]
  assert cli.main([*common, "--skip-arms", "vine"]) == 0
  assert cli.main([*common, "--list-cells"]) == 0
  assert capsys.readouterr().out.rstrip().endswith("partial:vine")

  (cell,) = _cells(out)
  assert runner.read_copula_data(cell) is not None
  pointwise = read_table(cell / "pointwise", fmt)
  assert pointwise.empty
  full = _config(settings=("iid",), references=(), noise_feature_seed=None)
  _run(full, tmp_path / "full")
  (other,) = _cells(tmp_path / "full")
  theirs = pd.read_csv(other / "pointwise.csv")
  assert list(pointwise.columns) == list(theirs.columns)
  if fmt == "parquet":
    assert pointwise.dtypes.to_dict() == theirs.dtypes.to_dict()
  for name in ("members", "scores"):
    assert read_table(cell / name, fmt).empty
  arms = read_table(cell / "arms", fmt)
  assert set(arms["status"]) == {"pending"}
  assert set(arms["decomposition"]) == {"vine"}
  timing = read_table(cell / "timing", fmt)
  assert not timing.empty
  assert timing["decomposition"].isna().all()

  suffix = f".{fmt}"
  for name in (*runner.TABLES, "scores_summary", "timing_summary"):
    assert (out / name).with_suffix(suffix).exists(), name
  pending = read_table(out / "pending_arms", fmt)
  assert list(pending["decomposition"]) == ["vine"]
  assert read_table(out / "prefix_summary", fmt).empty
  collected = collect([out], fmt=fmt)
  assert list(pending_arms(collected)["decomposition"]) == ["vine"]
  assert collected.tables["scores"].empty


#: The columns of a cell table that differ between two runs of one arm.
_RUN_COLUMNS = ["seconds", "rss_mb", "gpu_peak_alloc_mb", "finished"]


def _written(cell: Path, name: str, labels: set[str], fmt: str) -> pd.DataFrame:
  """A cell table's rows of ``labels`` as written, the run's columns out.

  A CSV table is read as its text, a parquet one with its types.
  """
  if fmt == "csv":
    path = cell / f"{name}.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
  else:
    frame = read_table(cell / name, fmt)
  frame = frame.drop(columns=_RUN_COLUMNS, errors="ignore")
  mine = frame["decomposition"].isin(labels)
  return cast("pd.DataFrame", frame[mine].reset_index(drop=True))


@pytest.mark.usefixtures("noisy")
@pytest.mark.parametrize("fmt", ["csv", "parquet"])
@pytest.mark.parametrize("variant", [True, False], ids=["folds2", "pending"])
def test_an_arm_added_to_a_cell_with_no_arm_is_the_one_beside_a_chain(
  tmp_path: Path, training: str, variant: bool, fmt: str
) -> None:
  """An arm added to a cell that held none must write what it writes beside.

  A cell computed with every arm skipped has no ``members`` or ``scores``
  and a ``pointwise`` table without rows. The arm added to it, a variant
  beside the pending one or the pending one itself, must write the rows it
  writes into a cell whose chain was fitted beside the skipped vine: to the
  character in CSV, and with the same types in parquet. A table without
  rows read back from disk must not retype the new rows' columns.
  """
  only = _config(
    settings=("iid",),
    references=(),
    noise_feature_seed=None,
    decompositions=("vine",),
    independence=False,
  )
  beside = replace(only, decompositions=("chain", "vine"))
  spec = runner.ArmSpec("vine", training if variant else None)
  skip = ("vine",) if variant else ()
  for config, name in ((only, "only"), (beside, "beside")):
    out = tmp_path / name
    run = RunConfig(out=out, device="cpu", fmt=fmt)
    runner.run_study(config, run, truths=TRUTHS, skip=("vine",))
    assert runner.add_arms(config, run, [spec], skip=skip, truths=TRUTHS) == 1
  (mine,) = _cells(tmp_path / "only")
  (theirs,) = _cells(tmp_path / "beside")
  assert mine.name == theirs.name
  pd.testing.assert_frame_equal(
    read_table(mine / "points", fmt), read_table(theirs / "points", fmt)
  )
  labels = {"vine", spec.label}
  for name in ("members", "scores", "pointwise", "timing", "arms"):
    rows = _written(mine, name, labels, fmt)
    assert not rows.empty, name
    pd.testing.assert_frame_equal(rows, _written(theirs, name, labels, fmt))
  arms = read_table(mine / "arms", fmt)
  done = arms[arms["decomposition"] == spec.label]
  assert set(done["status"]) == {"done"}
  assert set(arms["status"]) == ({"done", "pending"} if variant else {"done"})


def _series_config() -> StudyConfig:
  return StudyConfig(
    name="arms-s3",
    settings=("forecasting",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("ar-forecaster",),
    copula_backends=("noisy-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    decompositions=("chain", "vine", "recal"),
    k_max=2,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=20),
    device="cpu",
  )


def _digest(root: Path) -> dict[str, str]:
  """Every file under ``root`` by its relative path, as a content hash."""
  return {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(root.rglob("*"))
    if p.is_file()
  }


@pytest.mark.usefixtures("forecasters")
def test_arms_added_into_a_new_root_leave_the_source_whole(
  tmp_path: Path,
) -> None:
  """A refit pass into a new root must write nothing under the source.

  S3's d = 3 cells are read by finished summaries; the vine's onedir
  output, the training PITs and the recal PITs added to them must land in a
  root of their own, keyed alike. A cell that stored no margins has them
  refitted and checked, and its new folder must hold the refit's PITs, the
  check, the rebuilt vine and its output, the recal arm refitted with its
  PITs, each rebuild checked against the source's stored arm. A second
  call must find every cell done and fit nothing.
  """
  config = _series_config()
  source = tmp_path / "source"
  _run(config, source)
  (cell,) = _cells(source)
  (cell / runner.COPULA_DATA).unlink()
  before = _digest(source)
  into = tmp_path / "into"
  run = RunConfig(out=source, device="cpu", fmt="csv")
  arms = [runner.ArmSpec("vine", output="onedir"), runner.ArmSpec("recal")]

  def add() -> int:
    return runner.add_arms(
      config,
      run,
      arms,
      truths=TRUTHS,
      refit_margins=True,
      into=into,
      refit_tolerance=1e-3,
    )

  assert add() == 3
  assert _digest(source) == before
  manifest = json.loads((into / "manifest.json").read_text())
  assert manifest["source"] == str(source)
  new = into / "cells" / cell.name
  assert (new / "DONE").exists()
  for name in (runner.COPULA_DATA, runner.RECAL_PITS, "margin_refit.csv"):
    assert (new / name).exists(), name
  data = runner.read_copula_data(new)
  assert data is not None
  assert np.isnan(data["u"]).any()
  table = pd.read_csv(new / "arms.csv")
  assert set(table["decomposition"]) == {"vine-refit", "vine-onedir", "recal"}
  assert set(table["margins"]) == {"refit"}
  assert set(table["rebuild_of"]) == {"vine", "recal"}
  assert set(table["rebuild_check"]) == {"pass"}
  scores = pd.read_csv(new / "scores.csv")
  assert "chain" not in set(scores["decomposition"])
  assert add() == 0
  assert _digest(source) == before


@pytest.mark.usefixtures("forecasters")
def test_a_refit_beyond_the_tolerance_leaves_the_cell_out_of_the_new_root(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Margins refitted past the tolerance must not stop the pass.

  A batch over sixty cells must go on to the next cell, and the one left
  out must say why, keep its check for a look, and hold no ``DONE`` that a
  summary would read as finished. Called again, the pass must not refit it.
  """
  config = _series_config()
  source = tmp_path / "source"
  _run(config, source, skip=("vine",))
  (cell,) = _cells(source)
  (cell / runner.COPULA_DATA).unlink()
  fit = runner._fit_margins
  calls: list[int] = []

  def moved(*args: Any, **kwargs: Any) -> runner.FittedCell:
    calls.append(1)
    fitted = fit(*args, **kwargs)
    fitted.margin_logs = fitted.margin_logs - 0.01
    return fitted

  monkeypatch.setattr(runner, "_fit_margins", moved)
  run = RunConfig(out=source, device="cpu", fmt="csv")
  into = tmp_path / "into"
  for _ in range(2):
    added = runner.add_arms(
      config,
      run,
      [runner.ArmSpec("vine", output="onedir")],
      truths=TRUTHS,
      refit_margins=True,
      into=into,
      refit_tolerance=1e-3,
    )
    assert added == 0
  assert len(calls) == 1
  new = into / "cells" / cell.name
  assert "summed KL is within" in (new / "REFUSED").read_text()
  assert (new / "margin_refit.csv").exists()
  assert not (new / "DONE").exists()


@pytest.mark.usefixtures("noisy")
def test_the_cli_adds_into_a_new_root_and_records_its_run_there(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """``--into`` must reach the runner and leave ``--out`` unchanged.

  The source root is a finished run that summaries read; even the
  provenance line every process appends must go to the new root, and a
  refit tolerance given on the command line must be the one applied.
  """
  monkeypatch.setattr(
    cli, "run_study", partial(runner.run_study, truths=TRUTHS)
  )
  seen: dict[str, object] = {}

  def add(*args: Any, **kwargs: Any) -> int:
    seen.update(kwargs)
    return runner.add_arms(*args, truths=TRUTHS, **kwargs)

  monkeypatch.setattr(cli, "add_arms", add)
  path = tmp_path / "study.toml"
  path.write_text(_TOML)
  out, into = tmp_path / "out", tmp_path / "into"
  common = ["--config", str(path), "--out", str(out), "--format", "csv"]
  assert cli.main(common) == 0
  before = _digest(out)
  flags = ["--add-arm", "vine:onedir", "--into", str(into)]
  assert cli.main([*common, *flags, "--refit-tolerance", "0.001"]) == 0
  assert _digest(out) == before
  assert seen["into"] == into
  assert seen["refit_tolerance"] == pytest.approx(0.001)
  assert (into / "provenance.jsonl").exists()
  (cell,) = _cells(into)
  arms = pd.read_csv(cell / "arms.csv")
  assert set(arms["decomposition"]) == {"vine-refit", "vine-onedir"}
  with pytest.raises(SystemExit):
    cli.main([*common, "--into", str(into)])


@pytest.mark.usefixtures("noisy")
def test_the_orders_output_is_added_beside_onedir_from_one_fit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """``orders`` must come from the fit ``onedir`` reads, with its columns.

  The mixture over the drawing orders reads the same two directions of
  every pair as the one-direction density. A second fit for it would
  double the cost of the pass that adds both, and rows of other columns,
  or a mixture that equaled one of the other two, would not pair with the
  arms beside it in a summary.
  """
  out, into = tmp_path / "out", tmp_path / "into"
  config = _config()
  _run(config, out)
  fits: list[int] = []
  fit = RosenblattVinecop.fit

  def spy(self: RosenblattVinecop, *args: Any, **kw: Any) -> Any:
    fits.append(1)
    return fit(self, *args, **kw)

  monkeypatch.setattr(RosenblattVinecop, "fit", spy)
  arms = [runner.parse_arm("vine:onedir"), runner.parse_arm("vine:orders")]
  run = RunConfig(out=out, device="cpu", fmt="csv")
  runner.add_arms(config, run, arms, truths=TRUTHS, into=into)
  cells = _cells(into)
  # One rebuild of each member gives the refit, onedir and orders arms.
  assert len(fits) == len(cells) * config.k_max
  labels = {"vine-refit", "vine-onedir", "vine-orders"}
  for cell in cells:
    assert set(_rows(cell, "arms", labels)["decomposition"]) == labels
    for name in ("scores", "pointwise"):
      onedir = _rows(cell, name, {"vine-onedir"})
      orders = _rows(cell, name, {"vine-orders"})
      assert list(orders.columns) == list(onedir.columns)
      assert len(orders) == len(onedir)
    pointwise = _rows(cell, "pointwise", labels)
    ratio = {
      label: pointwise.loc[
        pointwise["decomposition"] == label, "copula_log_ratio"
      ].to_numpy()
      for label in labels
    }
    assert not np.allclose(ratio["vine-orders"], ratio["vine-onedir"])
    assert not np.allclose(ratio["vine-orders"], ratio["vine-refit"])


@pytest.mark.usefixtures("noisy")
def test_a_simplified_vines_orders_output_is_added_finite_and_done(
  tmp_path: Path, training: str
) -> None:
  """A simplified vine's ``orders`` output must be added done and finite.

  S4 adds ``svine:<training>:onedir`` and ``svine:<training>:orders`` to
  simplified-vine cells, with covariates and without. Left pending, the
  arm would be missing from that run's tables; non-finite at a test point,
  its scores would be too; equal to ``onedir``, it would compare nothing.
  """
  config = _config(decompositions=("svine",))
  out = tmp_path / "out"
  _run(config, out)
  arms = [
    runner.parse_arm(f"svine:{training}:onedir"),
    runner.parse_arm(f"svine:{training}:orders"),
  ]
  assert [arm.decomposition for arm in arms] == ["svine", "svine"]
  run = RunConfig(out=out, device="cpu", fmt="csv")
  assert runner.add_arms(config, run, arms, truths=TRUTHS) > 0
  fitted = f"svine-{training}"
  onedir, orders = f"{fitted}-onedir", f"{fitted}-orders"
  cells = _cells(out)
  covariates = {
    str(row["setting"]): int(row["p"])
    for row in (pd.read_csv(cell / "cells.csv").iloc[0] for cell in cells)
  }
  # The iid cell's pairs condition on its covariates.
  assert covariates["unconditional"] == 0
  assert covariates["iid"] > 0
  for cell in cells:
    status = pd.read_csv(cell / "arms.csv").set_index("decomposition")
    for label in (fitted, onedir, orders):
      assert status.loc[label, "status"] == "done"
    pointwise = _rows(cell, "pointwise", {onedir, orders})
    by_label = {
      label: pointwise.loc[
        pointwise["decomposition"] == label, "copula_log_ratio"
      ].to_numpy()
      for label in (onedir, orders)
    }
    assert len(by_label[orders]) == len(by_label[onedir]) > 0
    assert np.isfinite(by_label[orders]).all()
    assert not np.allclose(by_label[orders], by_label[onedir])
    scores = _rows(cell, "scores", {orders})
    numeric = scores.select_dtypes("number").to_numpy()
    assert len(scores) > 0
    assert np.isfinite(numeric[~np.isnan(numeric)]).all()


def _added(tmp_path: Path) -> tuple[StudyConfig, Path, Path, Path]:
  """A finished series cell and the onedir and recal arms added elsewhere."""
  config = _series_config()
  source = tmp_path / "source"
  _run(config, source)
  into = tmp_path / "into"
  runner.add_arms(
    config,
    RunConfig(out=source, device="cpu", fmt="csv"),
    [runner.ArmSpec("vine", output="onedir"), runner.ArmSpec("recal")],
    truths=TRUTHS,
    into=into,
  )
  (cell,) = _cells(source)
  return config, source, into, cell


def _arm_rows(frame: pd.DataFrame, label: str) -> pd.DataFrame:
  """One arm's rows, without the columns a summary adds."""
  mine = frame[frame["decomposition"] == label]
  kept = mine.drop(columns=["part"], errors="ignore").reset_index(drop=True)
  return cast("pd.DataFrame", kept)


@pytest.mark.usefixtures("forecasters")
def test_a_summary_reads_the_onedir_output_over_the_stored_arms(
  tmp_path: Path,
) -> None:
  """The overlay must add onedir and the recal PITs and change nothing else.

  S3 d = 3's onedir pass wrote its arms into a root of their own, beside a
  rebuilt vine and a recal arm fitted again. Read through the overlay with
  ``--supersede``, the averaged vine, the chain and recal must be the
  source's stored rows, the onedir rows those of the added root, and the
  cell folder a summary reads its recalibrated PITs from must hold the
  added root's. Reading the added root's cells alone would lose the
  stored arms; reading its recal or rebuilt vine would replace them.
  """
  _, source, into, cell = _added(tmp_path)
  before = _digest(source)
  out = tmp_path / "overlay"
  done = overlay.overlay_added(source, into, out, "csv")
  assert done.written == (cell.name,)
  assert done.left_out == {}
  assert _digest(source) == before
  got = collect(
    [source, out], fmt="csv", arms=("vine-onedir",), supersede=[(source, out)]
  )
  assert got.cell_dir(cell.name) == out / "cells" / cell.name
  scores = got.tables["scores"]
  stored = read_table(cell / "scores", "csv")
  added = read_table(into / "cells" / cell.name / "scores", "csv")
  for label in ("chain", "vine", "recal"):
    pd.testing.assert_frame_equal(
      _arm_rows(scores, label), _arm_rows(stored, label)
    )
  pd.testing.assert_frame_equal(
    _arm_rows(scores, "vine-onedir"), _arm_rows(added, "vine-onedir")
  )
  assert "vine-refit" not in set(scores["decomposition"])
  assert (got.cell_dir(cell.name) / runner.RECAL_PITS).read_bytes() == (
    into / "cells" / cell.name / runner.RECAL_PITS
  ).read_bytes()
  assert (got.cell_dir(cell.name) / runner.COPULA_DATA).read_bytes() == (
    cell / runner.COPULA_DATA
  ).read_bytes()
  again = overlay.overlay_added(source, into, out, "csv")
  assert again.written == ()
  assert again.kept == (cell.name,)


@pytest.mark.usefixtures("forecasters")
def test_a_cell_the_pass_refused_keeps_the_stored_copy(tmp_path: Path) -> None:
  """A cell the added root did not finish must not be overlaid.

  A refit refused by the tolerance leaves a REFUSED file and no DONE; the
  overlay must leave it out, saying why, so the summary reads the stored
  copy rather than a folder without the arm.
  """
  _, source, into, cell = _added(tmp_path)
  (into / "cells" / cell.name / "DONE").unlink()
  (into / "cells" / cell.name / "REFUSED").write_text("too far\n")
  out = tmp_path / "overlay"
  done = overlay.overlay_added(source, into, out, "csv")
  assert done.written == ()
  assert done.left_out[cell.name].startswith("refused")
  assert not (out / "cells" / cell.name).exists()


#: S3 d = 3's overlay: the recal arm replaced by the added root's, with the
#: recalibrated PITs and the transforms of the margins they came from.
_ONE_FIT = {
  "arms": ("vine-onedir", "recal"),
  "files": (runner.RECAL_PITS, runner.COPULA_DATA),
}


def _same_rows(got: pd.DataFrame, want: pd.DataFrame) -> None:
  """``got`` holds ``want``'s rows, read on ``want``'s columns by value.

  A merged table carries the union of both roots' columns, in its own
  order, and a column another arm fills with text reads back as object.
  """
  pd.testing.assert_frame_equal(
    got.reindex(columns=want.columns), want, check_dtype=False
  )


@pytest.mark.usefixtures("forecasters")
def test_a_named_stored_arm_is_replaced_by_the_added_fit(
  tmp_path: Path,
) -> None:
  """A named arm the source also holds must be read from the added root alone.

  S3's recalibrated constant copulas multiply the recal arm's density by
  ``c(V)``, with ``V`` from the recal PITs; both must come from one fit.
  Overlaid with ``--arm recal``, every table of the cell must hold the
  added root's recal rows and none of the source's, beside the source's
  chain and averaged vine, and the named files must be the added root's:
  merging the two recal fits would count the arm twice, and keeping the
  source's would pair it with another fit's ``V``.
  """
  _, source, into, cell = _added(tmp_path)
  out = tmp_path / "overlay"
  done = overlay.overlay_added(source, into, out, "csv", **_ONE_FIT)
  assert done.written == (cell.name,)
  added = into / "cells" / cell.name
  copy = out / "cells" / cell.name
  for name in overlay.TABLES:
    got = read_table(copy / name, "csv")
    stored = read_table(cell / name, "csv")
    theirs = read_table(added / name, "csv")
    for label in ("recal", "vine-onedir"):
      _same_rows(_arm_rows(got, label), _arm_rows(theirs, label))
    for label in ("chain", "vine"):
      _same_rows(_arm_rows(got, label), _arm_rows(stored, label))
  for name in _ONE_FIT["files"]:
    assert (copy / name).read_bytes() == (added / name).read_bytes()


@pytest.mark.usefixtures("forecasters")
def test_a_cell_without_a_named_arm_in_the_added_root_is_left_out(
  tmp_path: Path,
) -> None:
  """A named arm the added root did not finish must leave the cell out.

  The added root's recal PITs without its recal arm would leave the
  overlaid cell with the source's recal beside another fit's ``V``, or
  with no recal arm at all; the overlay must refuse the cell, saying
  which arm is missing, as it refuses a missing file.
  """
  _, source, into, cell = _added(tmp_path)
  arms = into / "cells" / cell.name / "arms.csv"
  table = pd.read_csv(arms)
  table[table["decomposition"] != "recal"].to_csv(arms, index=False)
  out = tmp_path / "overlay"
  done = overlay.overlay_added(source, into, out, "csv", **_ONE_FIT)
  assert done.written == ()
  assert "recal" in done.left_out[cell.name]
  assert not (out / "cells" / cell.name).exists()
