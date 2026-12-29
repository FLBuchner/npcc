"""The chain without covariates, ``chain-noz``, added beside a cell's chain.

Hermetic: the truth is :mod:`tests.experiments._study_dgp`'s Gaussian law,
whose copula moves with ``x1``, and the margins and copulas are fitted by a
linear-Gaussian backend that draws from the global torch generator on every
fit, so an arm that started from another random state than the chain's, or
read other transforms, would show in its numbers.
"""

from __future__ import annotations

import json
import runpy
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, cast

import pandas as pd
import pytest
import torch

from npcc.core import registry
from npcc.core.margin import MarginOptions
from npcc.experiments._study import RunConfig
from npcc.experiments.dgps import sobol_test_points
from npcc.experiments.study import runner
from npcc.experiments.study.config import DgpSpec, ForecastingSpec, StudyConfig
from tests.conftest import LinearGaussianBackend
from tests.experiments import _study_dgp

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/paper/chain_noz.py"
NOZ = runner.ArmSpec("chain", "noz")
TRUTHS = runner.Truths(
  draw_dgp=_study_dgp.draw_dgp,
  test_points=sobol_test_points,
  draw_series=_study_dgp.draw_series,
)


class NoisyWidths(LinearGaussianBackend):
  """A linear-Gaussian fit whose spread moves with the global generator.

  Each fit draws once from torch's global generator, and every fit and
  prediction records how many features it was given.
  """

  widths: ClassVar[list[int]] = []

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    NoisyWidths.widths.append(int(x.shape[1]))
    super()._fit_model(x, z)
    self._sd = self._sd * (1.0 + 0.01 * float(torch.rand(())))

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    NoisyWidths.widths.append(int(x.shape[1]))
    return super()._predict_quantiles(x, alphas)


@pytest.fixture(autouse=True)
def noisy() -> Iterator[None]:
  """Register ``"noisy-widths"`` for a test, its widths cleared."""

  def factory(**kwargs: object) -> NoisyWidths:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return NoisyWidths(**cast("MarginOptions", margin))

  registry.register_backend("noisy-widths", factory)
  NoisyWidths.widths.clear()
  try:
    yield
  finally:
    registry._REGISTRY.pop("noisy-widths", None)


class ConstantCovariates(_study_dgp.GaussianTruth):
  """The Gaussian truth with both covariates drawn at ``1/2``, always."""

  def sample_x(self, n: int, generator: torch.Generator) -> torch.Tensor:
    del generator
    return torch.full((n, self.p), 0.5, dtype=torch.float64)


def _constant_dgp(kind: str, d: int, *, seed: int) -> ConstantCovariates:
  truth = _study_dgp.draw_dgp(kind, d, seed=seed)
  return ConstantCovariates(truth.d, truth.rho, None)


def _constant_points(
  dgp: ConstantCovariates, *, m: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  x = dgp.sample_x(m, torch.Generator())
  return x, dgp.sample(x, torch.Generator().manual_seed(seed))


CONSTANT = runner.Truths(
  draw_dgp=_constant_dgp,
  test_points=_constant_points,
  draw_series=_study_dgp.draw_series,
)


def _config(**changes: Any) -> StudyConfig:
  base = StudyConfig(
    name="noz",
    settings=("iid",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("noisy-widths",),
    dgps=(
      DgpSpec("gauss", "gauss", unconditional_params={"fixed_x": {"x1": 0.5}}),
    ),
    decompositions=("chain",),
    k_max=3,
    test_points=32,
    test_prefixes=(16,),
    device="cpu",
  )
  return replace(base, **changes)


def _run(
  config: StudyConfig, out: Path, truths: runner.Truths = TRUTHS
) -> Path:
  """Compute the study's cells, then add ``chain-noz`` to them in place."""
  run = RunConfig(out=out, device="cpu", fmt="csv")
  runner.run_study(config, run, resume=True, truths=truths)
  NoisyWidths.widths.clear()
  assert runner.add_arms(config, run, [NOZ], truths=truths) == 1
  (cell,) = (p for p in (out / "cells").iterdir() if p.is_dir())
  return cell


def _pointwise(cell: Path, label: str) -> pd.DataFrame:
  frame = pd.read_csv(cell / "pointwise.csv")
  mine = frame[frame["decomposition"] == label]
  columns = ["member", "test_index", "log_ratio", "copula_log_ratio"]
  return cast(
    "pd.DataFrame", mine[columns].sort_values(["member", "test_index"])
  )


def _assert_noz_is_chain(cell: Path, exact: bool) -> None:
  noz, chain = _pointwise(cell, "chain-noz"), _pointwise(cell, "chain")
  assert len(noz) == len(chain) > 0
  for column in ("log_ratio", "copula_log_ratio"):
    left = torch.as_tensor(noz[column].to_numpy(copy=True))
    right = torch.as_tensor(chain[column].to_numpy(copy=True))
    if exact:
      assert torch.equal(left, right), column
    else:
      torch.testing.assert_close(left, right, rtol=0, atol=1e-8)


def test_without_covariates_to_leave_out_noz_is_the_chain(
  tmp_path: Path,
) -> None:
  """In an unconditional cell, chain-noz must be the chain, to the byte.

  There the chain conditions on no covariate, so leaving them out changes
  nothing; any difference would come from another random state, other
  transforms or other orders than the chain's, each a confound of the
  paired difference the arm exists for.
  """
  config = _config(settings=("unconditional",), noise_feature_seed=0)
  cell = _run(config, tmp_path / "out")
  _assert_noz_is_chain(cell, exact=True)


def test_with_constant_covariates_noz_is_the_chain(tmp_path: Path) -> None:
  """With covariates constant in every row, chain-noz must equal the chain.

  A constant column carries no information, so the two arms may differ by
  rounding alone; a larger difference would mean they were fitted on other
  data or from another random state.
  """
  cell = _run(_config(), tmp_path / "out", truths=CONSTANT)
  _assert_noz_is_chain(cell, exact=False)


def test_noz_leaves_the_covariates_out_of_every_regression(
  tmp_path: Path,
) -> None:
  """Every fit and prediction of chain-noz must see copula scores alone.

  At ``d = 3`` a chain factor conditions on one or two scores, plus the
  two covariates in the chain itself. A covariate column reaching chain-noz
  would leave it a chain under another name, and its difference from the
  chain would read as no effect of the covariates.
  """
  cell = _run(_config(), tmp_path / "out")
  assert set(NoisyWidths.widths) == {1, 2}
  noz, chain = _pointwise(cell, "chain-noz"), _pointwise(cell, "chain")
  assert not noz["copula_log_ratio"].equals(chain["copula_log_ratio"])


def test_noz_draws_the_chains_orders_and_records_its_own_training(
  tmp_path: Path,
) -> None:
  """chain-noz must hold the chain's orders, under a key of its own.

  Its members are drawn from the chain's seed; orders of another seed would
  compare two chains of other factorizations. Its ``arms`` row must name its
  training, so it is never read as the study's chain.
  """
  cell = _run(_config(), tmp_path / "out")
  members = pd.read_csv(cell / "members.csv").sort_values("member")
  orders = {
    label: members.loc[members["decomposition"] == label, "order"].tolist()
    for label in ("chain", "chain-noz")
  }
  assert len(orders["chain"]) == 3
  assert orders["chain-noz"] == orders["chain"]
  arms = pd.read_csv(cell / "arms.csv").set_index("decomposition")
  assert arms.loc["chain-noz", "training"] == "noz"
  assert arms.loc["chain-noz", "arm_key"] == NOZ.key
  assert arms.loc["chain", "arm_key"] != NOZ.key


def test_noz_is_an_arm_of_the_chain_or_the_vine_alone() -> None:
  """Recalibrated independence without covariates must be refused.

  Its factors' only features are the covariates, so without them it would
  fit nothing and still be scored as an arm.
  """
  assert runner.parse_arm("chain:noz") == NOZ
  assert NOZ.label == "chain-noz"
  assert runner.ArmSpec.from_label("chain-noz") == NOZ
  with pytest.raises(ValueError, match="must condition on the covariates"):
    runner.ArmSpec("recal", "noz")


@pytest.mark.usefixtures("register_ar_forecaster")
def test_a_forecasting_cell_refuses_noz(tmp_path: Path) -> None:
  """A forecasting cell must refuse chain-noz rather than fit it.

  Its regressions read the history through columns counted with the
  covariates, so dropping them alone would fit a forecaster of another
  window, or fail deep inside the backend.
  """
  config = StudyConfig(
    name="noz-s3",
    settings=("forecasting",),
    dims=(3,),
    ns=(60,),
    reps=1,
    backends=("ar-forecaster",),
    dgps=(DgpSpec("ar", "ar"),),
    decompositions=("chain",),
    k_max=1,
    forecasting=ForecastingSpec(context_lengths=(8,), test_steps=20),
    device="cpu",
  )
  run = RunConfig(out=tmp_path / "out", device="cpu", fmt="csv")
  runner.run_study(config, run, resume=True, truths=TRUTHS)
  with pytest.raises(ValueError, match="without covariates"):
    runner.add_arms(config, run, [NOZ], truths=TRUTHS)


def _script() -> Callable[[list[str]], int]:
  main = runpy.run_path(str(SCRIPT))["main"]
  return cast("Callable[[list[str]], int]", main)


def _added_into(tmp_path: Path) -> tuple[Path, Path, StudyConfig]:
  """A run of two replicates with chain-noz added into another root."""
  config = _config(reps=2)
  run = RunConfig(out=tmp_path / "out", device="cpu", fmt="csv")
  runner.run_study(config, run, resume=True, truths=TRUTHS)
  into = tmp_path / "into"
  added = runner.add_arms(config, run, [NOZ], truths=TRUTHS, into=into)
  assert added == 2
  return run.out, into, config


def test_the_summary_pairs_noz_with_the_source_roots_chain(
  tmp_path: Path,
) -> None:
  """Each entry must be chain-noz less the chain of the same cell and metric.

  The added root holds chain-noz alone; the chain must be read from the
  root its manifest names, at the full mixture and test design, or the
  difference would pair arms of other cells or other sizes. ``clear`` must
  be the t interval's verdict: at two replicates it asks for 12.7 standard
  errors, where ``beyond_2se`` asks for two.
  """
  out, into, _ = _added_into(tmp_path)
  assert _script()(["--into", str(into), "--out", str(tmp_path / "sum")]) == 0
  table = pd.read_csv(tmp_path / "sum" / "chain_noz.csv")
  entries = table[table["dgp"] != "all"].set_index("metric")
  expected: dict[str, list[float]] = {"kl": [], "copula_kl": []}
  for cell in sorted((out / "cells").iterdir()):
    noz = pd.read_csv(into / "cells" / cell.name / "scores.csv")
    chain = pd.read_csv(cell / "scores.csv")
    for metric, values in expected.items():

      def full(frame: pd.DataFrame, label: str, metric: str = metric) -> float:
        rows = frame[
          (frame["decomposition"] == label)
          & (frame["metric"] == metric)
          & (frame["n_test"] == frame["n_test"].max())
        ]
        return float(rows.loc[rows["k"].idxmax(), "value"])

      values.append(full(noz, "chain-noz") - full(chain, "chain"))
  for metric, values in expected.items():
    row = entries.loc[metric]
    assert row["units"] == 2
    assert row["versus_arm"] == "chain"
    assert row["mean"] == pytest.approx(sum(values) / 2)
    se = abs(values[0] - values[1]) / 2
    assert row["clear"] == (abs(sum(values) / 2) > 12.706204736 * se)
  pooled = table[(table["dgp"] == "all") & (table["d"] == "all")]
  assert set(pooled["metric"]) == {"kl", "copula_kl"}
  cells = pd.read_csv(tmp_path / "sum" / "cells.csv")
  assert set(cells["source"]) == {str(out)}


def test_the_summary_refuses_noz_of_other_orders_and_an_old_table(
  tmp_path: Path,
) -> None:
  """chain-noz drawn in other orders than its chain must not be paired.

  Neither may a table already written be replaced: a summary of cells not
  yet read is written unseen, and must never overwrite one that was.
  """
  _, into, _ = _added_into(tmp_path)
  summary = tmp_path / "sum"
  assert _script()(["--into", str(into), "--out", str(summary)]) == 0
  with pytest.raises(SystemExit, match="new folder"):
    _script()(["--into", str(into), "--out", str(summary)])
  cell = next(p for p in (into / "cells").iterdir() if p.is_dir())
  members = pd.read_csv(cell / "members.csv")
  members["order"] = members["order"].iloc[::-1].to_numpy()
  members.to_csv(cell / "members.csv", index=False)
  with pytest.raises(SystemExit, match="must draw the chain's orders"):
    _script()(["--into", str(into), "--out", str(tmp_path / "other")])


def test_the_design_comparison_pairs_replicates_of_shared_seeds(
  tmp_path: Path,
) -> None:
  """Each replicate's gain must be set against the other design's alike.

  Compared with itself, a design's gain less its own is zero in every
  replicate; a pairing by anything but the replicate would mix two
  replicates' gains and read as a difference. A replicate whose cells
  record other seeds must be refused, since the comparison rests on them.
  """
  out, into, _ = _added_into(tmp_path)
  argv = ["--into", str(into), "--compare", str(into), "--compare-dgp"]
  assert _script()([*argv, "gauss", "--out", str(tmp_path / "same")]) == 0
  table = pd.read_csv(tmp_path / "same" / "design.csv")
  entries = table[table["d"] != "all"]
  assert set(entries["metric"]) == {"kl", "copula_kl"}
  assert (entries["units"] == 2).all()
  assert entries["mean"].abs().max() == 0.0
  units = pd.read_csv(tmp_path / "same" / "units.csv")
  assert len(units) == 4
  other = tmp_path / "other"
  shutil.copytree(out, other / "out")
  shutil.copytree(into, other / "into")
  manifest = other / "into" / "manifest.json"
  record = json.loads(manifest.read_text())
  manifest.write_text(json.dumps({**record, "source": str(other / "out")}))
  cell = next(p for p in (other / "out" / "cells").iterdir() if p.is_dir())
  cells = pd.read_csv(cell / "cells.csv")
  cells["train_seed"] += 1
  cells.to_csv(cell / "cells.csv", index=False)
  argv = ["--into", str(into), "--compare", str(other / "into")]
  with pytest.raises(SystemExit, match="must share its seeds"):
    _script()([*argv, "--compare-dgp", "gauss", "--out", str(tmp_path / "x")])


def test_a_chain_refitted_beside_noz_is_read_apart_from_the_stored_one(
  tmp_path: Path,
) -> None:
  """A chain refitted in the pass must be its own column block and record.

  The main table must stay chain-noz less the stored chain, as S1's is; the
  refit enters only as ``refit_*`` columns and ``refit.csv``. Rebuilt on the
  CPU from the stored transforms and random state, the refit must not move
  the stored chain at any point: a shift there would mean the pass read
  other data than the chain did.
  """
  config = _config(reps=2)
  run = RunConfig(out=tmp_path / "out", device="cpu", fmt="csv")
  runner.run_study(config, run, resume=True, truths=TRUTHS)
  into = tmp_path / "into"
  arms = [NOZ, runner.ArmSpec("chain")]
  assert runner.add_arms(config, run, arms, truths=TRUTHS, into=into) == 4
  assert _script()(["--into", str(into), "--out", str(tmp_path / "sum")]) == 0
  table = pd.read_csv(tmp_path / "sum" / "chain_noz.csv")
  entries = table[table["dgp"] != "all"]
  assert (entries["refit_units"] == 2).all()
  pd.testing.assert_series_equal(
    entries["refit_mean"], entries["mean"], check_names=False
  )
  refit = pd.read_csv(tmp_path / "sum" / "refit.csv")
  assert len(refit) == 4
  assert refit["max_abs"].max() == 0.0
  units = pd.read_csv(tmp_path / "sum" / "units.csv")
  assert units["gain_refit"].equals(units["gain"])
