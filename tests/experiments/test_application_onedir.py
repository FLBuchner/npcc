"""The one-direction vine pass on A1's finished cells, on hermetic backends."""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core.extend import to_numpy

from npcc import FitControlsRosenblattBicop, RosenblattVinecop
from npcc.core import registry
from npcc.core.mixture import _structure_key
from npcc.experiments.application import cli
from npcc.experiments.application import onedir as onedir_module
from npcc.experiments.application.config import load_config
from npcc.experiments.application.data import write_synthetic
from npcc.experiments.application.forecast import (
  ARMS,
  copula_data,
  fit_margins,
  fit_mixtures,
)
from npcc.experiments.application.onedir import (
  AVERAGED,
  ONEDIR_MEMBER,
  ONEDIR_MIXTURE,
  LeanPair,
  RegressionLedger,
  lean_vines,
  onedir_logs,
)
from npcc.experiments.application.runner import Cell, load_series
from npcc.experiments.scores import joint_nll
from npcc.experiments.study._timing import StepTimer
from npcc.experiments.summary import application
from npcc.experiments.summary import cli as summary_cli
from tests.conftest import LinearGaussianBackend
from tests.experiments.test_application import (
  _CONFIG,
  _saturate_january_2,
  _WeatherAR,
)

if TYPE_CHECKING:
  from collections.abc import Callable, Iterator
  from pathlib import Path

#: Every vine on three variables, as the D-vines along three orders.
_STRUCTURES = (
  RVineStructure.from_order([1, 2, 3]),
  RVineStructure.from_order([2, 3, 1]),
  RVineStructure.from_order([3, 1, 2]),
)
_N_TEST = 3


def _sampled(vine: RosenblattVinecop) -> torch.Tensor:
  """A fully fitted vine's one-direction log density at its fitted rows."""
  return torch.stack(
    [p.u_given_vx_.fitted_logpdf() for row in vine.pair_copulas for p in row]
  ).sum(0)


def _lean(
  u: torch.Tensor,
  structures: tuple[RVineStructure, ...],
  controls: FitControlsRosenblattBicop,
  x: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], RegressionLedger]:
  ledger = RegressionLedger()
  logs = []
  for vine in lean_vines(structures, ledger, "cpu"):
    vine.fit(u, controls, x=x)
    pairs = [cast("LeanPair", p) for row in vine.pair_copulas for p in row]
    logs.append(torch.stack([p.sampled_logpdf() for p in pairs]).sum(0))
  return logs, ledger


def _needed(structures: tuple[RVineStructure, ...]) -> int:
  """The regressions the one-direction density reads at ``d = 3``.

  Counted from the structures alone. Each vine's two first-tree edges give
  the density's directions, ``order[e]`` given its partner; its second-tree
  edge reads the first variable's and its partner's conditional PITs given
  the shared variable, one of which may be the reverse of a density
  direction, and adds one regression of its own. A first-tree direction is
  one regression whichever vines read it.
  """
  first_tree: set[tuple[int, int]] = set()
  for s in structures:
    order = [int(v) for v in s.order]
    shared = int(s.struct_array(0, 0))
    first_tree.add((order[0], shared))
    first_tree.add((order[1], int(s.struct_array(0, 1))))
    first_tree.add((int(s.struct_array(1, 0)), shared))
  return len(first_tree) + len(structures)


@pytest.fixture
def fit_count(
  register_linear_gaussian_backend: None, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
  """Every :class:`LinearGaussianBackend` fit, counted as it happens."""
  del register_linear_gaussian_backend
  count: list[int] = []
  fit_model = LinearGaussianBackend._fit_model

  def counted(
    self: LinearGaussianBackend, x: torch.Tensor, z: torch.Tensor
  ) -> None:
    count.append(1)
    fit_model(self, x, z)

  monkeypatch.setattr(LinearGaussianBackend, "_fit_model", counted)
  return count


def _sample(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
  """A three-variable copula sample whose dependence moves with ``x``."""
  generator = torch.Generator().manual_seed(seed)
  x = torch.rand(n, 1, generator=generator, dtype=torch.float64)
  z = torch.randn(n, 3, generator=generator, dtype=torch.float64)
  z[:, 1] += 0.7 * z[:, 0] + 0.5 * x[:, 0]
  z[:, 2] += 0.4 * z[:, 1] - 0.6 * z[:, 0] * x[:, 0]
  ranks = z.argsort(0).argsort(0).double()
  return (ranks + 0.5) / n, x


def test_only_the_regressions_the_density_reads_are_fitted(
  fit_count: list[int],
) -> None:
  """The pass must fit only the sampler's directions and what feeds them.

  The cost rule: a full vine fits both directions of each of its three
  pairs, 18 regressions for the three vines at ``d = 3``. The one-direction
  density reads one direction per edge and the conditional PITs of the
  second tree, and the first tree's regressions are shared between the
  vines. Fitting more would spend the GPU hours the rule saves; fitting
  less, or other directions, would change the density, which must equal
  the sampled directions of the full vines bit for bit.
  """
  u, x = _sample(300, seed=11)
  controls = FitControlsRosenblattBicop(
    backend="linear-gaussian", transform="probit", device="cpu", pit_folds=1
  )
  logs, ledger = _lean(u, _STRUCTURES, controls, x=x)
  expected = _needed(_STRUCTURES)
  assert ledger.fitted == len(fit_count) == expected
  # At most the six first-tree directions and one per vine, of 18.
  assert expected <= 9
  assert ledger.requested > ledger.fitted
  del fit_count[:]
  for lean, s in zip(logs, _STRUCTURES, strict=True):
    full = RosenblattVinecop(None, s, device="cpu").fit(u, controls, x=x)
    torch.testing.assert_close(lean, _sampled(full), rtol=0.0, atol=0.0)
  assert len(fit_count) == 18


def test_the_one_direction_density_has_mass_one(
  register_skewed_shift_backend: None,
) -> None:
  """Each lean vine's density must integrate to one over the unit cube.

  The pass exists for a normalized vine density. Its pairs follow a fixed law
  that ignores the data, whose two directions disagree, so the vine fitted
  on the points of a grid reads, at every point, the density of the
  fitted vine there: a pass that took the wrong direction on an edge, or
  mixed them, would integrate to something else.
  """
  del register_skewed_shift_backend
  m, limit = 24, 6.0
  step = 2.0 * limit / m
  axis = -limit + step * (torch.arange(m, dtype=torch.float64) + 0.5)
  z = torch.cartesian_prod(axis, axis, axis)
  log_weight = (
    -0.5 * (z * z).sum(1) - 1.5 * math.log(2.0 * math.pi) + 3 * math.log(step)
  )
  controls = FitControlsRosenblattBicop(
    backend="skewed-shift", transform="probit", device="cpu", pit_folds=1
  )
  logs, _ = _lean(torch.special.ndtr(z), _STRUCTURES, controls)
  for log in logs:
    assert torch.exp(log + log_weight).sum().item() == pytest.approx(
      1.0, abs=1e-3
    )


@pytest.fixture
def config(tmp_path: Path) -> Path:
  """One station across the year boundary, as A1's tests have it."""
  write_synthetic(
    tmp_path,
    n_stations=1,
    start=dt.date(2020, 12, 15),
    end=dt.date(2021, 1, 3),
    measured=True,
  )
  path = tmp_path / "application.toml"
  path.write_text(_CONFIG.format(root=tmp_path, past="false"))
  return path


@pytest.fixture
def forecaster(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
  """Register :class:`_WeatherAR`; count every fit of one of its margins."""
  fits: list[int] = []
  fit = cast("Callable[..., object]", _WeatherAR.fit)

  def counted(self: _WeatherAR, *args: object, **kwargs: object) -> object:
    fits.append(1)
    return fit(self, *args, **kwargs)

  monkeypatch.setattr(_WeatherAR, "fit", counted)
  registry.register_backend(
    "ar-forecaster",
    _WeatherAR,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )
  try:
    yield fits
  finally:
    registry._REGISTRY.pop("ar-forecaster", None)


def test_the_pass_reads_the_vines_the_run_drew(
  config: Path, forecaster: list[int]
) -> None:
  """The members must be the run's vines, read in the sampler's direction.

  The draws a cell scores come from the vines :func:`fit_mixtures` drew and
  fitted; a one-direction density of other structures, other controls or
  other copula data would not be the density of those draws. On a one-step
  forecaster, each member must equal the run's member's sampled directions.
  """
  del forecaster
  cfg = load_config(config)
  series = load_series(cfg, Cell(0, 8))
  timer = StepTimer(torch.device("cpu"), {})
  margins = fit_margins(series, "cpu", timer)
  u = copula_data(margins.pits)
  mixture = fit_mixtures(series, u, "cpu", timer)["vine-mixture"]
  members, structures, ledger = onedir_logs(series, u, "cpu", timer)
  vines = [cast("RosenblattVinecop", m) for m in mixture.members]
  assert [_structure_key(s) for s in structures] == [
    _structure_key(v.structure) for v in vines
  ]
  for log, vine in zip(members, vines, strict=True):
    np.testing.assert_array_equal(log, to_numpy(_sampled(vine)))
  assert ledger.fitted < 6 * len(vines)
  fit_row = timer.rows[-1]
  assert fit_row["decomposition"] == ONEDIR_MEMBER
  assert fit_row["regressions"] == ledger.fitted


def _run(config: Path, *extra: str, folder: str = "run") -> Path:
  out = config.parent / folder
  argv = ["run", "--config", str(config), "--out", str(out), *extra]
  assert cli.main(argv) == 0
  return out


def _onedir(config: Path, run: Path, out: Path, *extra: str) -> int:
  argv = ["onedir", "--config", str(config), "--run", str(run)]
  return cli.main([*argv, "--out", str(out), *extra])


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
  return {
    str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
    for p in folder.rglob("*")
    if p.is_file()
  }


def test_the_pass_writes_beside_the_run_and_never_in_it(
  config: Path, forecaster: list[int]
) -> None:
  """No stored file may change, and a finished cell is never fitted again.

  The run folder holds A1's results; the pass reads its PITs and must not
  write a byte there, nor around it. Its own folder mirrors the cell
  names under the run's signature, so the collect step can pair the two;
  a restarted array task must find its cells done and fit nothing. The
  regressions it reports must be the fits it made, fewer than the full
  vines', and a cell the run has not finished must be refused.
  """
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  before = _snapshot(run)
  inside = run / "onedir"
  with pytest.raises(ValueError, match="outside the run folder"):
    _onedir(config, run, inside, *l8)
  assert not inside.exists()
  out = config.parent / "onedir"
  n = len(forecaster)
  assert _onedir(config, run, out, *l8) == 0
  assert _snapshot(run) == before
  manifest = json.loads((out / "manifest.json").read_text())
  assert manifest == json.loads((run / "manifest.json").read_text())
  cell = out / "cells" / "s000_L8"
  assert (cell / "DONE").exists()
  regressions = pd.read_csv(cell / "regressions.csv")
  fitted = int(regressions["fitted"].iloc[0])
  assert fitted == len(forecaster) - n
  assert fitted < int(regressions["averaged"].iloc[0]) == 18
  scores = pd.read_csv(cell / "log_scores.csv")
  assert set(scores["arm"]) == {ONEDIR_MIXTURE, ONEDIR_MEMBER}
  assert len(scores) == 2 * _N_TEST
  with (
    np.load(cell / "logs.npz") as logs,
    np.load(run / "cells" / "s000_L8" / "predictions.npz") as stored,
  ):
    tests = np.flatnonzero(stored["test"])
    for arm in (ONEDIR_MIXTURE, ONEDIR_MEMBER):
      np.testing.assert_allclose(
        scores.loc[scores["arm"] == arm, "joint_nll"],
        joint_nll(logs[arm][tests], stored["logpdf"][tests]),
      )
  n = len(forecaster)
  mine = _snapshot(out)
  assert _onedir(config, run, out, *l8) == 0
  assert len(forecaster) == n
  assert {k: v for k, v in _snapshot(out).items() if "cells" in k} == {
    k: v for k, v in mine.items() if "cells" in k
  }
  assert _snapshot(run) == before
  with pytest.raises(ValueError, match="finished cells.*s000_L6"):
    _onedir(config, run, config.parent / "other", "--format", "csv")


def test_the_summary_reads_the_one_direction_vine_as_the_vine(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """With ``--onedir`` the vine arms must be the one-direction vines.

  The plan makes the normalized vine the main comparison with the chain and
  sends the averaged vine to the supplement: every table that pairs with the
  vine mixture must read the one-direction log score, the averaged ones
  staying under their own names. The pass runs at the main L alone (here
  L = 8 in place of 730): a cell there without it must be refused, rather
  than mix the two vines in one arm, while a cell at the other L is read
  with the vine's log score blank, never filled with the averaged one.
  """
  del forecaster
  for module in (application, onedir_module):
    monkeypatch.setattr(module, "A1_MAIN_LENGTH", 8)
  run = _run(config, "--format", "csv")
  only6, only8 = tmp_path / "onedir6", tmp_path / "onedir8"
  for out, length in ((only6, "6"), (only8, "8")):
    argv = ("--context-lengths", length, "--format", "csv")
    assert _onedir(config, run, out, *argv) == 0
  argv = ["collect", "--config", str(config), "--run", str(run)]
  argv += ["--format", "csv"]
  with pytest.raises(ValueError, match=r"L = 8.*one-direction.*s000_L8"):
    cli.main([*argv, "--onedir", str(only6), "--out", str(tmp_path / "no")])
  selection = tmp_path / "selection"
  argv += ["--onedir", str(only8)]
  assert cli.main([*argv, "--out", str(selection)]) == 0
  record = json.loads((selection / "selection.json").read_text())
  assert record["vine_log_score"] == "one-direction"
  averaged = {f"vine-mixture{AVERAGED}", f"vine{AVERAGED}"}
  assert set(record["arms"]) == {*ARMS, *averaged}
  scores = pd.read_csv(selection / "log_scores.csv")
  vines = scores[scores["arm"].isin({"vine-mixture", "vine"})]
  assert set(vines["context_length"]) == {8}
  stored = pd.concat(
    pd.read_csv(run / "cells" / key / "log_scores.csv")
    for key in ("s000_L6", "s000_L8")
  )
  mine = pd.read_csv(only8 / "cells" / "s000_L8" / "log_scores.csv")
  keys = ["context_length", "issue"]
  for name, source, arm in (
    ("vine-mixture", mine, ONEDIR_MIXTURE),
    ("vine", mine, ONEDIR_MEMBER),
    (f"vine-mixture{AVERAGED}", stored, "vine-mixture"),
    ("chain-mixture", stored, "chain-mixture"),
  ):
    got = scores[scores["arm"] == name].sort_values(keys)
    want = source[source["arm"] == arm].sort_values(keys)
    np.testing.assert_allclose(got["joint_nll"], want["joint_nll"])
  members = pd.read_csv(selection / "members.csv")
  assert set(members["decomposition"]) == {"vine", f"vine{AVERAGED}", "chain"}
  paired = pd.read_csv(selection / "summary_paired.csv")
  logs = paired[paired["score"] == "joint_nll"]
  ours = logs[logs["primary"] == "vine-mixture"]
  assert set(ours["context_length"]) == {8}
  assert set(ours["reference"]) >= averaged | {"chain-mixture"}
  summary = tmp_path / "a1"
  argv = ["a1", "--in", str(run), "--format", "csv", "--onedir", str(only8)]
  assert summary_cli.main([*argv, "--out", str(summary)]) == 0
  # The supplement repeats the main table's rows, so it holds every entry.
  table = pd.read_csv(summary / "table_a1a_supplement.csv")
  nll = table[table["score"] == "joint_nll"].set_index(
    ["context_length", "arm"]
  )
  for length, group in scores.groupby("context_length"):
    for arm in ("vine-mixture", f"vine-mixture{AVERAGED}"):
      mean = group.loc[group["arm"] == arm, "joint_nll"].mean()
      if arm == "vine-mixture" and length == 6:
        assert np.isnan(nll.loc[(length, arm), "mean"])
        assert nll.loc[(length, arm), "note"] == "not computed"
      else:
        assert nll.loc[(length, arm), "mean"] == pytest.approx(mean)
  energy = table[
    (table["score"] == "energy") & (table["arm"] == "vine-mixture")
  ]
  assert set(energy.loc[energy["mean"].notna(), "context_length"]) == {6, 8}
  figure = pd.read_csv(summary / "figure_a1b.csv").set_index("context_length")
  wide = scores.pivot_table(
    index="context_length", columns="arm", values="joint_nll"
  )
  np.testing.assert_allclose(
    figure.loc[8, "vine-mixture"],
    wide.loc[8, "independence"] - wide.loc[8, "vine-mixture"],
  )
  assert np.isnan(figure.loc[6, "vine-mixture"])
  # The run's own summaries read the averaged vine as the vine; passed
  # through, their averaged log scores take their own names.
  passed = pd.read_csv(summary / "a1_paired.csv")
  nll = passed[passed["score"] == "joint_nll"]
  assert not (set(nll["primary"]) | set(nll["reference"])) & {
    "vine-mixture",
    "vine",
  }


def _main_length_8(monkeypatch: pytest.MonkeyPatch) -> None:
  """The pass's main L, 730 for A1, as L = 8 here."""
  for module in (application, onedir_module):
    monkeypatch.setattr(module, "A1_MAIN_LENGTH", 8)


def test_the_one_direction_vine_is_scored_without_the_saturated_days(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The table without the RH = 100 days must hold the one-direction vine.

  Collected with ``--onedir``, the vine mixture is the one-direction
  density in every table that pairs with it; a table computed from the
  cells' own log scores would set the averaged vine in its place, and the
  one-direction vine, the main comparison at L = 730, would be missing
  from it.
  """
  del forecaster
  _main_length_8(monkeypatch)
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  only8 = tmp_path / "onedir8"
  assert _onedir(config, run, only8, *l8) == 0
  selection = tmp_path / "selection"
  argv = ["collect", "--config", str(config), "--run", str(run), *l8]
  argv += ["--onedir", str(only8), "--out", str(selection)]
  assert cli.main(argv) == 0
  table = pd.read_csv(
    selection / "summary_added_after_l365_logscore_rh_lt100.csv"
  )
  rows = table[
    (table["primary"] == "vine-mixture") & (table["mirrors"] == "paired")
  ].set_index("reference")
  assert {"chain-mixture", f"vine-mixture{AVERAGED}"} <= set(rows.index)
  mine = pd.read_csv(only8 / "cells" / "s000_L8" / "log_scores.csv")
  stored = pd.read_csv(run / "cells" / "s000_L8" / "log_scores.csv")
  onedir_nll = mine[mine["arm"] == ONEDIR_MIXTURE].set_index("issue")
  chain = stored[stored["arm"] == "chain-mixture"].set_index("issue")
  diff = onedir_nll["joint_nll"] - chain["joint_nll"]
  assert rows.loc["chain-mixture", "primary_minus_reference"] == pytest.approx(
    diff.mean()
  )


def test_every_arm_is_compared_without_the_saturated_days(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Without the RH = 100 days, every arm must be set against both references.

  A gain counts only if it holds against the chain rule and against the
  one-direction vine. The run's own table without these days holds neither
  the constant copulas, which the constant stage scores later, nor the
  one-direction vine as a reference for them; the summary's table must
  hold every arm less each reference on the days kept, read as the final
  job stages them, with Table A1-a's signs, and mark itself as added.
  """
  del forecaster
  _main_length_8(monkeypatch)
  _saturate_january_2(config)
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  only8 = tmp_path / "onedir8"
  assert _onedir(config, run, only8, *l8) == 0
  base = ["--config", str(config), "--run", str(run), *l8]
  collected = tmp_path / "collect"
  argv = ["collect", *base, "--onedir", str(only8), "--out", str(collected)]
  assert cli.main(argv) == 0
  constant = tmp_path / "constant"
  argv = ["constant", *base, "--criterion", "bic", "--out", str(constant)]
  assert cli.main(argv) == 0
  stage = tmp_path / "stage"
  stage.mkdir()
  (stage / "cells").symlink_to(run / "cells")
  (stage / "manifest.json").symlink_to(run / "manifest.json")
  (stage / "selection.json").symlink_to(collected / "selection.json")
  for path in [
    *collected.glob("summary_*.csv"),
    *constant.glob("summary_*.csv"),
    constant / "constant_log_scores.csv",
  ]:
    (stage / path.name).symlink_to(path)
  summary = tmp_path / "a1"
  argv = ["a1", "--in", str(stage), "--format", "csv", "--onedir", str(only8)]
  assert summary_cli.main([*argv, "--out", str(summary)]) == 0
  table = pd.read_csv(summary / "table_a1a_rh_lt100.csv")
  assert table["added_after_l365"].all()
  assert set(table["score"]) == {"joint_nll"}
  rows = table[table["context_length"] == 8].set_index("arm")
  arms = {"vine-mixture", "chain-mixture", "constant-vine", "constant-gaussian"}
  assert arms <= set(rows.index)
  assert ((rows["n_cases_all"] - rows["n_cases"]) == 1).all()
  logs = pd.concat(
    [
      pd.read_csv(collected / "log_scores.csv"),
      pd.read_csv(constant / "constant_log_scores.csv"),
    ]
  )
  logs = logs[logs["context_length"] == 8]
  wide = logs.pivot(index="issue", columns="arm", values="joint_nll")
  wet = pd.read_csv(collected / "summary_added_after_l365_saturated_days.csv")
  dry = wide.drop(index=wet.loc[wet["context_length"] == 8, "issue"])
  assert len(dry) == len(wide) - 1
  for arm in ("constant-vine", "constant-gaussian"):
    assert rows.loc[arm, "diff_chain_mean"] == pytest.approx(
      (dry[arm] - dry["chain-mixture"]).mean()
    )
    assert rows.loc[arm, "diff_mean"] == pytest.approx(
      (dry[arm] - dry["vine-mixture"]).mean()
    )
    assert rows.loc[arm, "diff_chain_low"] <= rows.loc[arm, "diff_chain_high"]
  assert not (
    summary / "a1_added_after_l365_constant_logscore_rh_lt100.csv"
  ).exists()


def test_the_constant_copulas_are_paired_with_the_one_direction_vine(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The one-direction vine, the paper's vine, had no constant-copula rows.

  The constant stage pairs the constant copulas with the vine mixture the
  cells stored, the averaged vine, and collect's table without the
  saturated days holds the run's arms alone, so neither paired table set
  the constant copulas against the one-direction vine. Read as the final
  job stages it, the summary must append each constant copula less the
  one-direction vine where the pass reached (L = 8 here, 730 for A1) and,
  without the saturated days, less the chain mixture at every L, leaving
  the rows the two tables already held as they were, in order.
  """
  del forecaster
  _main_length_8(monkeypatch)
  _saturate_january_2(config)
  run = _run(config, "--format", "csv")
  only8 = tmp_path / "onedir8"
  argv8 = ("--context-lengths", "8", "--format", "csv")
  assert _onedir(config, run, only8, *argv8) == 0
  base = ["--config", str(config), "--run", str(run), "--format", "csv"]
  collected = tmp_path / "collect"
  argv = ["collect", *base, "--onedir", str(only8), "--out", str(collected)]
  assert cli.main(argv) == 0
  constant = tmp_path / "constant"
  argv = ["constant", *base, "--criterion", "bic", "--out", str(constant)]
  assert cli.main(argv) == 0
  stage = tmp_path / "stage"
  stage.mkdir()
  (stage / "cells").symlink_to(run / "cells")
  (stage / "manifest.json").symlink_to(run / "manifest.json")
  (stage / "selection.json").symlink_to(collected / "selection.json")
  for path in [
    *collected.glob("summary_*.csv"),
    *constant.glob("summary_*.csv"),
    constant / "constant_log_scores.csv",
  ]:
    (stage / path.name).symlink_to(path)
  summary = tmp_path / "a1"
  argv = ["a1", "--in", str(stage), "--format", "csv", "--onedir", str(only8)]
  assert summary_cli.main([*argv, "--out", str(summary)]) == 0
  constant_logs = pd.read_csv(constant / "constant_log_scores.csv")
  constants = sorted(set(constant_logs["arm"]))
  assert {"constant-vine", "constant-gaussian"} <= set(constants)
  logs = pd.concat([pd.read_csv(collected / "log_scores.csv"), constant_logs])
  wet = pd.read_csv(collected / "summary_added_after_l365_saturated_days.csv")
  assert len(wet) > 0

  written = pd.read_csv(
    constant / "summary_added_after_l365_constant_paired.csv"
  )
  paired = pd.read_csv(summary / "a1_added_after_l365_constant_paired.csv")
  before, added = paired.iloc[: len(written)], paired.iloc[len(written) :]
  pd.testing.assert_series_equal(
    before["mean"], written["mean"], check_names=False
  )
  # The draw scores' rows already pair with the vine mixture, whose draws
  # are the one-direction density's; its log score is the averaged vine's.
  logged = before[before["score"] == "joint_nll"]
  assert not (logged["subtrahend"] == "vine-mixture").any()
  assert added["added_after_l365"].all()
  assert set(added["subtrahend"]) == {"vine-mixture"}
  assert set(added["score"]) == {"joint_nll"}
  assert set(added["margins"]) == {"own"}
  assert sorted(zip(added["context_length"], added["minuend"])) == [
    (8, arm) for arm in constants
  ]
  wide = logs[logs["context_length"] == 8].pivot(
    index="issue", columns="arm", values="joint_nll"
  )
  for _, row in added.iterrows():
    diff = wide[row["minuend"]] - wide["vine-mixture"]
    assert row["mean"] == pytest.approx(diff.mean())
    assert row["n_cases"] == len(wide)
    assert row["low"] <= row["high"]

  collect_dry = pd.read_csv(
    collected / "summary_added_after_l365_logscore_rh_lt100.csv"
  )
  dry_table = pd.read_csv(summary / "a1_added_after_l365_logscore_rh_lt100.csv")
  before = dry_table.iloc[: len(collect_dry)]
  added = dry_table.iloc[len(collect_dry) :]
  pd.testing.assert_series_equal(
    before["primary_minus_reference"],
    collect_dry["primary_minus_reference"],
    check_names=False,
  )
  assert set(added["mirrors"]) == {"added_after_l365_constant_paired"}
  assert added["added_after_l365"].all()
  want = sorted(
    (length, arm, reference)
    for arm in constants
    for length, reference in (
      (6, "chain-mixture"),
      (8, "chain-mixture"),
      (8, "vine-mixture"),
    )
  )
  got = zip(added["context_length"], added["primary"], added["reference"])
  assert sorted(got) == want
  for _, row in added.iterrows():
    length = row["context_length"]
    mine = logs[logs["context_length"] == length].pivot(
      index="issue", columns="arm", values="joint_nll"
    )
    dry = mine.drop(index=wet.loc[wet["context_length"] == length, "issue"])
    diff = dry[row["primary"]] - dry[row["reference"]]
    assert row["primary_minus_reference"] == pytest.approx(diff.mean())
    assert row["n_cases"] == len(dry)
    assert row["n_cases_all"] == len(mine)


def test_the_one_direction_log_scores_are_marked_as_added(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Table A1-a must mark the one-direction vines' log scores as added.

  The one-direction pass ran after the results at L = 365 were read, so
  its log scores are additions as the constant copulas' are; unmarked,
  the vine's log score at L = 730 would read as part of the analysis
  fixed before. The chain's log score, and the vine's draw scores, which
  the cells computed, stay unmarked.
  """
  del forecaster
  _main_length_8(monkeypatch)
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  only8 = tmp_path / "onedir8"
  assert _onedir(config, run, only8, *l8) == 0
  summary = tmp_path / "a1"
  argv = ["a1", "--in", str(run), "--format", "csv", "--onedir", str(only8)]
  assert summary_cli.main([*argv, "--out", str(summary)]) == 0
  table = pd.read_csv(summary / "table_a1a_supplement.csv").set_index(
    ["context_length", "score", "arm"]
  )
  marked = table["added_after_l365"].astype(bool)
  assert marked.loc[(8, "joint_nll", "vine-mixture")].all()
  assert marked.loc[(8, "joint_nll", "vine")].all()
  assert not marked.loc[(8, "joint_nll", "chain-mixture")].any()
  assert not marked.loc[(8, "joint_nll", f"vine-mixture{AVERAGED}")].any()
  assert not marked.loc[(8, "energy", "vine-mixture")].any()


def test_the_paired_one_direction_log_scores_are_marked_as_added(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """a1_paired must mark the one-direction vines' log-score rows as added.

  Read through ``collect --onedir``, as the final job stages it, the
  paired table's vine mixture less each arm on the log score is the
  pass's density, computed after the results at L = 365 were read. Left
  unmarked, those rows would read as part of the analysis fixed before,
  while Table A1-a marks the same scores as added. The draw scores, which
  the cells computed, stay as collect wrote them, and no value changes.
  """
  del forecaster
  _main_length_8(monkeypatch)
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  only8 = tmp_path / "onedir8"
  assert _onedir(config, run, only8, *l8) == 0
  base = ["--config", str(config), "--run", str(run), *l8]
  collected = tmp_path / "collect"
  argv = ["collect", *base, "--onedir", str(only8), "--out", str(collected)]
  assert cli.main(argv) == 0
  stage = tmp_path / "stage"
  stage.mkdir()
  (stage / "cells").symlink_to(run / "cells")
  (stage / "manifest.json").symlink_to(run / "manifest.json")
  (stage / "selection.json").symlink_to(collected / "selection.json")
  for path in collected.glob("summary_*.csv"):
    (stage / path.name).symlink_to(path)
  summary = tmp_path / "a1"
  argv = ["a1", "--in", str(stage), "--format", "csv", "--onedir", str(only8)]
  assert summary_cli.main([*argv, "--out", str(summary)]) == 0
  keys = ["context_length", "score", "primary", "reference"]
  written = pd.read_csv(collected / "summary_paired.csv").set_index(keys)
  paired = pd.read_csv(summary / "a1_paired.csv").set_index(keys)
  assert paired.index.equals(written.index)
  pd.testing.assert_series_equal(
    paired["primary_minus_reference"], written["primary_minus_reference"]
  )
  vines = set(application.ONEDIR_ARMS.values())
  frame = paired.reset_index()
  vine = frame["primary"].isin(vines) | frame["reference"].isin(vines)
  log = vine & (frame["score"] == "joint_nll")
  assert log.sum() > 0
  assert frame.loc[log, "added_after_l365"].all()
  drawn = written.reset_index()
  pd.testing.assert_series_equal(
    frame.loc[~log, "added_after_l365"],
    drawn.loc[~log, "added_after_l365"],
  )
  energy = vine & (frame["score"] == "energy")
  assert energy.sum() > 0
  assert not frame.loc[energy, "added_after_l365"].any()


def test_the_pass_and_recal_must_have_read_the_same_pits(
  config: Path,
  forecaster: list[int],
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A summary must refuse one-direction scores of other PITs than the run's.

  The pass may run before the recal arm is added, as it reads nothing recal
  writes; both read the cell's ``predictions.npz``. If those PITs could
  differ between the two, the vine and recal arms of one case would stand
  on different margins and their difference would mean nothing. Added in
  either order, they must be collected; a run cell whose PITs no longer
  match what the pass recorded, or a pass cell with no record, must be
  refused by ``collect`` and by ``npcc-summary a1`` alike.
  """
  del forecaster
  for module in (application, onedir_module):
    monkeypatch.setattr(module, "A1_MAIN_LENGTH", 8)
  l8 = ("--context-lengths", "8", "--format", "csv")
  run = _run(config, *l8)
  out = tmp_path / "onedir"
  assert _onedir(config, run, out, *l8) == 0
  _run(config, *l8, "--add-arm", "recal")
  cell, mine = run / "cells" / "s000_L8", out / "cells" / "s000_L8"
  record = json.loads((mine / application.PITS_RECORD).read_text())
  digest = application.stored_pits_digest(cell / "predictions.npz")
  assert record == {"predictions_sha256": digest}
  argv = ["collect", "--config", str(config), "--run", str(run), *l8]
  argv += ["--onedir", str(out)]
  assert cli.main([*argv, "--out", str(tmp_path / "both")]) == 0
  scores = pd.read_csv(tmp_path / "both" / "log_scores.csv")
  assert {"recal", "vine-mixture", f"vine-mixture{AVERAGED}"} <= set(
    scores["arm"]
  )
  summary = ["a1", "--in", str(run), "--format", "csv", "--onedir", str(out)]
  assert summary_cli.main([*summary, "--out", str(tmp_path / "a1")]) == 0

  with np.load(cell / "predictions.npz") as stored:
    arrays = {name: stored[name] for name in stored.files}
  arrays["pits"] = np.clip(arrays["pits"] + 1e-6, 0.0, 1.0)
  np.savez(cell / "predictions.npz", **arrays)
  with pytest.raises(ValueError, match="computed from the PITs"):
    cli.main([*argv, "--out", str(tmp_path / "moved")])
  with pytest.raises(SystemExit):
    summary_cli.main([*summary, "--out", str(tmp_path / "a1-moved")])
  (mine / application.PITS_RECORD).unlink()
  with pytest.raises(ValueError, match="computed from the PITs"):
    cli.main([*argv, "--out", str(tmp_path / "unrecorded")])
