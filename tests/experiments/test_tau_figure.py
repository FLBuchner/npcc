"""The figure of Kendall's tau against Z, and the rebuilt fits it draws from.

Hermetic: the truths and the mixtures' members are Gaussian copulas whose
correlation moves with the point, and the rebuilt cells are those of
:mod:`tests.experiments.test_study_arms`, fitted by its linear-Gaussian
backend.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn, cast

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.core import RosenblattVinecop, registry, select_structure
from npcc.core._forecast import active_rows
from npcc.core.errors import MissingBackendDependencyError
from npcc.experiments import tau_figure
from npcc.experiments.application.scores import VARIABLES
from npcc.experiments.application.series import MODELED
from npcc.experiments.constant import constant_samplers
from npcc.experiments.study import runner
from npcc.experiments.study.config import StudyConfig
from tests.experiments.test_study_arms import (
  TRUTHS,
  _cells,
  _recal_config,
  _run,
  noisy,
)

# `noisy` is the fixture the rebuild tests use, imported to be found.
assert noisy


def _ndtri(u: torch.Tensor) -> torch.Tensor:
  return math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)


def _ndtr(z: torch.Tensor) -> torch.Tensor:
  return 0.5 * torch.erfc(-z / math.sqrt(2.0))


def _gaussian(
  w: torch.Tensor, rho: torch.Tensor, pair: tuple[int, int]
) -> torch.Tensor:
  """Gaussian-copula draws: ``pair`` at correlation ``rho``, others free."""
  z = _ndtri(w.to(torch.float64))
  i, j = pair
  out = z.clone()
  out[:, j] = rho * z[:, i] + torch.sqrt(1.0 - rho * rho) * z[:, j]
  return _ndtr(out)


class PathTruth:
  """S1's shape: four covariates, and pair ``pair`` moves with ``s_x``."""

  def __init__(self, d: int = 3, pair: tuple[int, int] = (0, 2)) -> None:
    self.d = d
    self.p = 4
    self.n_uniforms = d
    self.pair = pair

  def from_uniforms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    s = 0.5 * (x[:, 1] + x[:, 2])
    return _gaussian(w, 0.9 * (2.0 * s - 1.0), self.pair)


class Member:
  """A mixture member: a Gaussian copula on ``pair``, its rho read off x."""

  def __init__(
    self, pair: tuple[int, int], rho: float | None = None, column: int = 1
  ) -> None:
    self.pair = pair
    self.rho = rho
    self.column = column
    self.seen: list[torch.Tensor] = []

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    self.seen.append(w.clone())
    if self.rho is not None or x is None:
      rho = torch.full((w.shape[0],), self.rho or 0.0, dtype=torch.float64)
    else:
      rho = 0.9 * (2.0 * x[:, self.column] - 1.0)
    return _gaussian(w, rho, self.pair)


class Constant:
  """A constant Gaussian copula with one extra uniform it ignores."""

  n_uniforms = 4

  def __init__(self, rho: float) -> None:
    self.rho = rho

  def simulate(self, n: int, uniforms: np.ndarray) -> np.ndarray:
    assert uniforms.shape == (n, self.n_uniforms)
    w = torch.as_tensor(uniforms[:, :3])
    rho = torch.full((n,), self.rho, dtype=torch.float64)
    return _gaussian(w, rho, (0, 1)).numpy()


@pytest.mark.parametrize("rho", [-0.5, 0.3, 0.8])
def test_tau_from_draws_is_the_gaussian_copulas_tau(rho: float) -> None:
  """The tau of Gaussian-copula draws must be ``2 asin(rho) / pi``.

  The figure's taus are read off draws, so a wrong estimator -- a rank
  correlation of another kind, or a tau of the wrong columns -- would bend
  every curve with nothing else to show it.
  """
  generator = torch.Generator().manual_seed(1)
  w = torch.rand((20000, 2), generator=generator, dtype=torch.float64)
  u = _gaussian(w, torch.full((20000,), rho, dtype=torch.float64), (0, 1))
  tau = tau_figure.kendall_tau(u[:, 0].numpy(), u[:, 1].numpy())
  assert tau == pytest.approx(2.0 / math.pi * math.asin(rho), abs=0.015)
  constant = tau_figure.pair_taus(u.numpy())
  assert constant.shape == (1,)
  assert constant[0] == pytest.approx(tau)


def test_every_point_draws_from_the_same_uniforms() -> None:
  """Each point must invert the same levels, so curves move with Z alone.

  Fresh uniforms at each point would add the draws' own noise to every
  step of a curve. A member that ignores Z must therefore give the same
  tau at every point, to the bit, and see the same levels at each.
  """
  fixed = Member((0, 1), rho=0.5)
  panel = tau_figure.panel_s1(
    PathTruth(),
    {"chain": [fixed]},
    {},
    n_draws=200,
    n_truth=500,
    s=np.array([0.1, 0.5, 0.9]),
  )
  chain = panel.frame[panel.frame["estimator"] == "chain"]
  assert chain["tau"].nunique() == 1
  levels = torch.cat(fixed.seen).reshape(3, 200, 3)
  torch.testing.assert_close(levels[0], levels[1], rtol=0, atol=0)
  torch.testing.assert_close(levels[0], levels[2], rtol=0, atol=0)


def test_the_pair_is_chosen_from_the_truth_alone() -> None:
  """The pair shown must be the truth's most variable, whatever the fits do.

  Here the truth moves pair (1, 3) with Z and a mixture moves pair (1, 2)
  far more; a pair chosen from the estimators would show the latter, on
  which no truth moves.
  """
  wild = Member((0, 1), column=1)
  panel = tau_figure.panel_s1(
    PathTruth(pair=(0, 2)),
    {"chain": [wild]},
    {"constant-gaussian": Constant(0.3)},
    n_draws=300,
    n_truth=2000,
  )
  assert panel.pair == (0, 2)
  assert set(panel.frame["pair"]) == {"Y1-Y3"}
  sd = panel.pair_sd.set_index("pair")["truth_sd"]
  assert sd.idxmax() == "Y1-Y3"
  assert tau_figure.choose_pair(np.array([[0.1, 0.2], [0.1, 0.5]])) == 1
  truth = panel.frame[panel.frame["estimator"] == "truth"]
  assert len(truth) == len(tau_figure.S_GRID)
  assert truth["tau"].is_monotonic_increasing
  constant = panel.frame[panel.frame["estimator"] == "constant-gaussian"]
  assert len(constant) == 1
  assert constant["z"].isna().all()


def test_the_constant_samplers_tau_is_that_of_the_copula_they_fit() -> None:
  """A constant copula's tau must be that of the data it was fitted on.

  The figure reads the constant copulas through their ``simulate``; levels
  and the vine's member choice read from the wrong columns, or draws read
  on the wrong pair, would give each a tau that is not its fit's.
  """
  generator = torch.Generator().manual_seed(3)
  w = torch.rand((800, 3), generator=generator, dtype=torch.float64)
  u = _gaussian(w, torch.full((800,), 0.5, dtype=torch.float64), (0, 2))
  samplers = constant_samplers(u.numpy(), [select_structure(u)])
  assert set(samplers) == set(tau_figure.CONSTANT_ARMS)
  assert samplers["constant-vine"].n_uniforms == 4
  assert samplers["constant-gaussian"].n_uniforms == 3
  panel = tau_figure.panel_s1(
    PathTruth(pair=(0, 2)), {}, samplers, n_truth=5000
  )
  constant = panel.frame[panel.frame["estimator"].isin(samplers)]
  expected = 2.0 / math.pi * math.asin(0.5)
  assert constant["tau"].to_numpy() == pytest.approx([expected] * 2, abs=0.06)


def test_a_mixture_draws_each_point_from_the_member_its_choice_picks() -> None:
  """Each draw must come from the member its choice names, as A1's do.

  A mixture that drew every point from one member, or ignored the
  choices, would show that member's tau as the mixture's.
  """
  low, high = Member((0, 1), rho=-0.9), Member((0, 1), rho=0.9)
  levels = torch.full((4, 2), 0.3, dtype=torch.float64)
  choices = np.array([0.1, 0.6, 0.2, 0.9])
  u = tau_figure.mixture_draws([low, high], levels, choices)
  assert [len(m.seen[0]) for m in (low, high)] == [2, 2]
  assert u[0, 1] == u[2, 1]
  assert u[1, 1] == u[3, 1]
  assert u[0, 1] != u[1, 1]
  with pytest.raises(ValueError, match="one row per draw"):
    tau_figure.mixture_draws([low], levels, choices[:2])


class SeriesLaw:
  """A one-step law whose pair (1, 2) strengthens day by day."""

  def __init__(self, days: int) -> None:
    self.days = days

  def sample(
    self, generator: torch.Generator, t: int | None = None, n: int = 1
  ) -> torch.Tensor:
    assert t is not None
    w = torch.rand((n, 3), generator=generator, dtype=torch.float64)
    rho = torch.full((n,), 0.8 * t / self.days, dtype=torch.float64)
    return _gaussian(w, rho, (0, 1))


class Forecaster(Member):
  """A member that checks every draw forecasts its own day."""

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    rows = active_rows()
    assert rows is not None and x is not None
    torch.testing.assert_close(x[:, 0].long(), rows)
    return super().inverse_rosenblatt(w, x=x)


def test_series_panel_draws_every_seventh_day_and_the_truth_on_every_day() -> (
  None
):
  """The mixtures must forecast every 7th test day, the truth every day.

  A draw read outside its day's forecast would give every day the same
  dependence, the forecast after the series; a stride off by one would
  draw days A1 does not. The truth is shown on every test day.
  """
  first, steps = 100, 30
  x = torch.arange(first + steps, dtype=torch.float64).reshape(-1, 1)
  member = Forecaster((0, 1), rho=0.4)
  panel = tau_figure.panel_s3(
    SeriesLaw(first + steps),
    {"vine": [member]},
    {},
    x=x,
    test_rows=np.arange(first, first + steps),
    n_draws=100,
    n_truth=2000,
  )
  frame = panel.frame
  assert panel.pair == (0, 1)
  truth = frame[frame["estimator"] == "truth"]
  assert truth["day"].tolist() == list(range(steps))
  vine = frame[frame["estimator"] == "vine"]
  assert vine["day"].tolist() == [0, 7, 14, 21, 28]
  assert (vine["n_draws"] == 100).all()


def _a1_cell(root: Path, station: int, length: int, seed: int) -> Path:
  """An A1 cell whose draws are independent within a day, shifted by day."""
  rng = np.random.default_rng(seed)
  cell = root / f"s{station:03d}_L{length}"
  cell.mkdir(parents=True)
  issue = np.arange("2021-01-01", "2021-03-01", 7, dtype="datetime64[D]")
  shift = rng.normal(size=(len(issue), 1)) * 50.0
  draws: dict[str, np.ndarray] = {}
  for arm in ("chain-mixture", "vine-mixture", "independence"):
    values = rng.normal(size=(len(issue), 100, len(VARIABLES)))
    values[..., 0] += shift
    values[..., 1] += shift
    draws[arm] = values.astype(np.float32)
  np.savez(
    cell / "draws.npz",
    allow_pickle=False,
    issue=issue,
    variables=np.array(VARIABLES),
    **draws,
  )
  days = np.arange("2020-12-01", "2021-03-01", dtype="datetime64[D]")
  pits = rng.random((len(days), len(MODELED)))
  pits[:, 1] = pits[:, 0]
  np.savez(
    cell / "predictions.npz",
    issue=days,
    test=days >= np.datetime64("2021-01-01"),
    pits=pits,
  )
  (cell / "DONE").touch()
  return cell


def test_panel_c_never_pools_the_draws_of_different_days(
  tmp_path: Path,
) -> None:
  """A tau of A1 must be read within a day, then averaged over days.

  Here the draws are independent within each day, but both variables move
  together from day to day, as forecasts do with the season: pooled over
  the month, the draws would show a strong tau that no day has.
  """
  cells = [_a1_cell(tmp_path, s, 365, s) for s in range(3)]
  with np.load(cells[0] / "draws.npz") as stored:
    pooled = stored["vine-mixture"][:5].reshape(-1, len(VARIABLES))
  assert tau_figure.kendall_tau(pooled[:, 0], pooled[:, 1]) > 0.5
  constants = {"constant-vine": Constant(0.5)}
  panel = tau_figure.panel_a1(
    cells,
    context_length=365,
    constants_for=lambda cell: constants,
    n_constant=500,
  )
  frame = panel.frame
  drawn = frame[frame["estimator"].isin(["chain", "vine"])]
  assert set(drawn["month"]) == {1, 2}
  assert (drawn["tau"].abs() < 0.1).all()
  assert (drawn["units"] == 3).all()
  pits = frame[frame["estimator"] == "pits"]
  assert pits["tau"].tolist() == pytest.approx([1.0, 1.0])
  assert set(pits["month"]) == {1, 2}
  (constant,) = frame[frame["estimator"] == "constant-vine"].itertuples()
  assert constant.units == 3
  assert np.isnan(constant.month)


def test_l730_waits_for_the_final_summary(tmp_path: Path) -> None:
  """A1 at L = 730 must not be read until its final summary exists.

  Without the check, the panel would read L = 730 before the summary that
  covers both context lengths and the constant copulas, which the plan
  rules out. A summary missing an arm at either length is not the final
  one; L = 365, read before the rules, needs no summary.
  """
  cells = [_a1_cell(tmp_path / "run", 0, 730, 0)]
  with pytest.raises(ValueError, match="no summary"):
    tau_figure.panel_a1(cells, context_length=730)
  summary = tmp_path / "summary"
  summary.mkdir()
  rows = [
    {"context_length": length, "arm": arm}
    for length in tau_figure.A1_CONTEXT_LENGTHS
    for arm in ("vine-mixture", *tau_figure.CONSTANT_ARMS)
  ]
  main = [r for r in rows if r["arm"] == "vine-mixture"]
  constant = [r for r in rows if r["arm"] != "vine-mixture"]
  pd.DataFrame(main).to_csv(summary / "table_a1a.csv", index=False)
  stations = summary / f"{tau_figure.A1_SUMMARY_TABLES[1]}.csv"
  pd.DataFrame(constant[:-1]).to_csv(stations, index=False)
  with pytest.raises(ValueError, match="constant-gaussian"):
    tau_figure.panel_a1(cells, context_length=730, summary=summary)
  pd.DataFrame(constant).to_csv(stations, index=False)
  panel = tau_figure.panel_a1(cells, context_length=730, summary=summary)
  assert not panel.frame.empty
  tau_figure.check_a1_summary(None, 365)
  with pytest.raises(ValueError, match="cells named"):
    tau_figure.panel_a1(cells, context_length=365)


def _a1_corrected_cell(root: Path, station: int, length: int) -> Path:
  """A corrected A1 cell whose draws are independent within a day.

  Temperature and humidity move together from day to day, as forecasts do
  with the season; each constant copula draws its own tau on every day; the
  corrected PITs of the test days are equal in both variables.
  """
  rng = np.random.default_rng(station)
  cell = root / "cells" / f"s{station:03d}_L{length}"
  cell.mkdir(parents=True)
  issue = np.arange("2021-01-01", "2021-03-01", 7, dtype="datetime64[D]")
  shift = rng.normal(size=(len(issue), 1)) * 50.0
  draws: dict[str, np.ndarray] = {}
  for arm in ("independence", *tau_figure.A1_CORRECTED_ARMS):
    values = rng.normal(size=(len(issue), 200, len(MODELED)))
    values[..., :2] += shift[..., None]
    draws[arm] = values.astype(np.float32)
  for arm, rho in zip(tau_figure.CONSTANT_ARMS, (0.0, 1.0), strict=True):
    values = rng.normal(size=(len(issue), 200, len(MODELED)))
    values[..., 1] = rho * values[..., 0] + (1 - rho) * values[..., 1]
    draws[arm] = values.astype(np.float32)
  test_issue = np.arange("2021-01-01", "2021-03-01", dtype="datetime64[D]")
  v_test = rng.random((len(test_issue), len(MODELED)))
  v_test[:, 1] = v_test[:, 0]
  np.savez(
    cell / "draws.npz",
    allow_pickle=False,
    v_test=v_test,
    test_issue=test_issue.astype("datetime64[ns]"),
    pit_variables=np.array(MODELED),
    **draws,
  )
  scores = pd.DataFrame(
    [
      {"issue": str(day), "arm": arm, "margins": margins}
      for arm in draws
      for margins in ("own", "independence")
      for day in issue
    ]
  )
  scores.to_csv(cell / "draw_scores.csv", index=False)
  (cell / "DONE").touch()
  return cell


def test_corrected_panel_c_reads_days_constants_and_corrected_pits(
  tmp_path: Path,
) -> None:
  """Panel (c) on corrected PITs must read each day alone, as A1's does.

  Pooled over the month, the day-to-day shift would show a strong tau that
  no day has. The constant copulas, drawn on every day by the run, must
  give one tau each, and the observed series must be the corrected PITs of
  the test days, here equal in both variables.
  """
  run = tmp_path / "run"
  cells = [_a1_corrected_cell(run, s, 730) for s in range(3)]
  summary = tmp_path / "summary"
  summary.mkdir()
  pd.DataFrame(
    [
      {"context_length": length, "arm": arm}
      for length in tau_figure.A1_CONTEXT_LENGTHS
      for arm in tau_figure.CONSTANT_ARMS
    ]
  ).to_csv(summary / "log_scores.csv", index=False)
  panel = tau_figure.panel_a1_corrected(
    cells, context_length=730, summary=summary
  )
  frame = panel.frame
  drawn = frame[frame["estimator"].isin(tau_figure.A1_CORRECTED_ARMS)]
  assert set(drawn["estimator"]) == set(tau_figure.A1_CORRECTED_ARMS)
  assert set(drawn["month"]) == {1, 2}
  assert (drawn["tau"].abs() < 0.1).all()
  assert (drawn["units"] == 3).all()
  pits = frame[frame["estimator"] == "pits"]
  assert pits["tau"].tolist() == pytest.approx([1.0, 1.0])
  constants = frame[frame["estimator"].isin(tau_figure.CONSTANT_ARMS)]
  assert constants["month"].isna().all()
  by_name = dict(zip(constants["estimator"], constants["tau"], strict=True))
  assert by_name["constant-vine"] == pytest.approx(0.0, abs=0.05)
  assert by_name["constant-gaussian"] == pytest.approx(1.0)
  assert (constants["n_draws"] == 200).all()


def test_corrected_panel_c_refuses_what_it_cannot_place(
  tmp_path: Path,
) -> None:
  """Panel (c) on corrected PITs must not guess its draws' days or skip L.

  The draws are stored without their issues: draw scores that do not list
  one day per stored day would put the draws in the wrong months. At
  L = 730, nothing is read before the run's collect output covers both
  context lengths and the constant copulas.
  """
  run = tmp_path / "run"
  cell = _a1_corrected_cell(run, 0, 730)
  with pytest.raises(ValueError, match="no summary"):
    tau_figure.panel_a1_corrected([cell], context_length=730)
  summary = tmp_path / "summary"
  summary.mkdir()
  rows = [{"context_length": 730, "arm": a} for a in tau_figure.CONSTANT_ARMS]
  pd.DataFrame(rows).to_csv(summary / "log_scores.csv", index=False)
  with pytest.raises(ValueError, match="lacks"):
    tau_figure.panel_a1_corrected([cell], context_length=730, summary=summary)
  short = _a1_corrected_cell(run, 1, 365)
  scores = pd.read_csv(short / "draw_scores.csv")
  scores.iloc[1:].to_csv(short / "draw_scores.csv", index=False)
  with pytest.raises(ValueError, match="one issue per day"):
    tau_figure.panel_a1_corrected([short], context_length=365)


def test_corrected_panel_c_command_writes_the_panel(tmp_path: Path) -> None:
  """The a1-corrected command must write panel (c) from the run's cells.

  It must also refuse --no-constants rather than drop the constant
  copulas the run drew.
  """
  run = tmp_path / "run"
  for s in range(2):
    _a1_corrected_cell(run, s, 365)
  out = tmp_path / "out"
  args = ["a1-corrected", "--in", str(run), "--context-length", "365"]
  assert tau_figure.main([*args, "--out", str(out)]) == 0
  frame = pd.read_csv(out / "panel_c.csv")
  assert set(frame["estimator"]) == {
    *tau_figure.A1_CORRECTED_ARMS,
    *tau_figure.CONSTANT_ARMS,
    "pits",
  }
  assert (frame["units"] == 2).all()
  with pytest.raises(ValueError, match="no-constants"):
    tau_figure.main([*args, "--out", str(tmp_path / "b"), "--no-constants"])


def _snapshot(out: Path) -> dict[str, bytes]:
  return {
    str(p.relative_to(out)): p.read_bytes()
    for p in sorted(out.rglob("*"))
    if p.is_file()
  }


def _rebuild(config: StudyConfig, out: Path, key: str) -> runner.RebuiltCell:
  return runner.rebuild_arms(
    config,
    out,
    key,
    [runner.ArmSpec("chain"), runner.ArmSpec("vine")],
    device="cpu",
    fmt="csv",
    truths=TRUTHS,
  )


@pytest.mark.usefixtures("noisy")
def test_a_rebuild_reproduces_the_stored_arms_and_writes_nothing(
  tmp_path: Path,
) -> None:
  """A rebuilt chain and vine must be the stored ones, and touch no file.

  The figure draws from fits rebuilt from a cell; one rebuilt from another
  random state or other transforms would not be the fit the paper scores,
  and a rebuild that wrote into the cell would change a run's record. On
  one device the rebuild is exact, and every check passes.
  """
  config = _recal_config()
  out = tmp_path / "run"
  _run(config, out)
  before = _snapshot(out)
  key = _cells(out)[0].name
  rebuilt = _rebuild(config, out, key)
  assert _snapshot(out) == before
  assert rebuilt.margins == "stored"
  assert rebuilt.margin_check is None
  assert rebuilt.passed
  for record in rebuilt.checks():
    assert record["rebuild_check"] == "pass"
    assert record["rebuild_max_abs_diff"] == 0.0
  assert {r["what"] for r in rebuilt.checks()} == {"chain", "vine"}
  vines = rebuilt.arms["vine"][0].members
  assert vines and all(isinstance(m, RosenblattVinecop) for m in vines)


@pytest.mark.usefixtures("noisy")
def test_refitted_margins_are_checked_before_the_arms_are_used(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A cell without stored transforms must have its margins checked.

  Its margins are fitted again; were they not compared with the stored
  ones, a refit on another card could move the fits the figure draws from
  unseen. An exact refit passes; one that moves a margin's mean log
  density beyond the tolerance fails the rebuild.
  """
  config = _recal_config()
  out = tmp_path / "run"
  _run(config, out)
  key = _cells(out)[0].name
  (out / "cells" / key / runner.COPULA_DATA).unlink()
  shutil.copytree(out, tmp_path / "moved")
  rebuilt = _rebuild(config, out, key)
  assert rebuilt.margins == "refit"
  assert rebuilt.margin_check is not None
  assert rebuilt.margin_check["check"] == "pass"
  assert rebuilt.margin_check["max_abs_diff"] == 0.0
  assert rebuilt.passed
  fit = runner._fit_margins

  def moved(*args: Any, **kwargs: Any) -> runner.FittedCell:
    fitted = fit(*args, **kwargs)
    shift = torch.zeros_like(fitted.margin_logs)
    shift[:, 0] = 2 * runner.MARGIN_MATCH_TOLERANCE
    fitted.margin_logs = fitted.margin_logs + shift
    return fitted

  monkeypatch.setattr(runner, "_fit_margins", moved)
  failed = _rebuild(config, tmp_path / "moved", key)
  assert failed.margin_check is not None
  assert failed.margin_check["check"] == "fail"
  assert failed.margin_check["mean_diff_margin_logpdf_0"] == pytest.approx(
    2 * runner.MARGIN_MATCH_TOLERANCE
  )
  assert not failed.passed


@pytest.mark.usefixtures("noisy")
def test_a_rebuild_refuses_another_study_or_an_arm_the_cell_lacks(
  tmp_path: Path,
) -> None:
  """A rebuild must refuse a run of another study and an arm not stored.

  Rebuilt under another configuration, the cell's seeds would draw another
  truth and other members; an arm the cell lacks has nothing to be checked
  against.
  """
  config = _recal_config()
  out = tmp_path / "run"
  _run(config, out)
  key = _cells(out)[0].name
  other = replace(config, k_max=3)
  with pytest.raises(ValueError, match="signature"):
    _rebuild(other, out, key)
  with pytest.raises(ValueError, match="must hold arm"):
    runner.rebuild_arms(
      config,
      out,
      key,
      [runner.ArmSpec("vine", "folds10")],
      device="cpu",
      fmt="csv",
      truths=TRUTHS,
    )


@pytest.mark.usefixtures("noisy")
def test_backends_are_created_on_the_cpu_before_anything_is_fitted(
  tmp_path: Path,
) -> None:
  """A missing forecaster package or model must fail before any fit.

  A backend imports its package when it is created, which a rebuild does
  only once it fits the margins, on a GPU and after a queue. Created first
  on the CPU with the cell's own settings, a missing package, or a model
  path that does not exist, must fail at once and name the backend.
  """
  config = _recal_config()
  cell = runner.resolve_cells(config, 317, TRUTHS)[0]
  assert runner.check_backends(config, cell) == ["noisy-gaussian"]
  factory = registry._REGISTRY["noisy-gaussian"].factory

  def absent(**kwargs: object) -> NoReturn:
    raise MissingBackendDependencyError("install the forecaster")

  registry.register_backend("absent", absent)
  registry.register_backend("pathed", factory, kwarg_types={"model_path": str})
  try:
    missing = replace(config, backends=("absent",))
    (cell,) = runner.resolve_cells(missing, 317, TRUTHS)
    with pytest.raises(MissingBackendDependencyError, match="forecaster"):
      runner.check_backends(missing, cell)
    nowhere = str(tmp_path / "no-model")
    pathed = replace(
      config,
      backends=("pathed",),
      backend_kwargs={"pathed": {"model_path": nowhere}},
    )
    (cell,) = runner.resolve_cells(pathed, 317, TRUTHS)
    with pytest.raises(FileNotFoundError, match="pathed"):
      runner.check_backends(pathed, cell)
    (tmp_path / "no-model").mkdir()
    assert runner.check_backends(pathed, cell) == ["pathed"]
  finally:
    registry._REGISTRY.pop("absent", None)
    registry._REGISTRY.pop("pathed", None)


class FlatLaw(SeriesLaw):
  """A law whose pair (1, 2) keeps one rho on every day."""

  def __init__(self, days: int, rho: float) -> None:
    super().__init__(days)
    self.rho = rho

  def sample(
    self, generator: torch.Generator, t: int | None = None, n: int = 1
  ) -> torch.Tensor:
    assert t is not None
    w = torch.rand((n, 3), generator=generator, dtype=torch.float64)
    return _gaussian(w, torch.full((n,), self.rho, dtype=torch.float64), (0, 1))


def test_the_truth_given_the_covariates_reads_the_truths_uniforms() -> None:
  """The second truth line must draw every day from the truth's uniforms.

  Drawn from the truth's own law it must give the truth's taus exactly; any
  other uniforms would add noise between the two lines that no difference
  of the laws explains. It is drawn on every test day, on the pair the
  truth chose, and left out unless asked for.
  """
  first, steps = 50, 10
  x = torch.zeros(first + steps, 1, dtype=torch.float64)
  law = SeriesLaw(first + steps)
  rows = np.arange(first, first + steps)
  same = tau_figure.panel_s3(
    law, {}, {}, x=x, test_rows=rows, n_truth=500, covariate_law=law
  ).frame
  truth = same[same["estimator"] == "truth"]
  given = same[same["estimator"] == tau_figure.TRUTH_COVARIATES]
  assert given["day"].tolist() == list(range(steps))
  np.testing.assert_array_equal(given["tau"], truth["tau"])
  assert set(given["pair"]) == set(truth["pair"])
  flat = tau_figure.panel_s3(
    law,
    {},
    {},
    x=x,
    test_rows=rows,
    n_truth=2000,
    covariate_law=FlatLaw(60, 0.5),
  ).frame
  level = flat[flat["estimator"] == tau_figure.TRUTH_COVARIATES]["tau"]
  # Kendall's tau of a Gaussian copula at rho = 0.5 is 1/3.
  assert level.to_numpy() == pytest.approx(1.0 / 3.0, abs=0.03)
  alone = tau_figure.panel_s3(
    law, {}, {}, x=x, test_rows=rows, n_truth=500
  ).frame
  assert tau_figure.TRUTH_COVARIATES not in set(alone["estimator"])


class Refit:
  """A refitted cell's arms: one two-member chain, one arm without truth."""

  def __init__(self, joint: np.ndarray, copula: np.ndarray) -> None:
    self.joint, self.copula = joint, copula

  def arms(self) -> list[tuple[str, str, np.ndarray, np.ndarray | None]]:
    zeros = np.zeros((1, self.joint.shape[1]))
    return [
      ("chain", "tabpfn-quantiles", self.joint, self.copula),
      ("independence", "none", zeros, None),
    ]


def _pointwise(joint: np.ndarray, copula: np.ndarray) -> pd.DataFrame:
  k, n = joint.shape
  chain = pd.DataFrame(
    {
      "decomposition": "chain",
      "copula_backend": "tabpfn-quantiles",
      "member": np.repeat(np.arange(k), n),
      "test_index": np.tile(np.arange(n), k),
      "log_ratio": joint.reshape(-1),
      "copula_log_ratio": copula.reshape(-1),
    }
  )
  independence = pd.DataFrame(
    {
      "decomposition": "independence",
      "copula_backend": "none",
      "member": 0,
      "test_index": np.arange(n),
      "log_ratio": 0.0,
      "copula_log_ratio": np.nan,
    }
  )
  # The stored table's rows need not be in member order.
  return pd.concat([independence, chain]).sample(frac=1.0, random_state=1)


def test_a_refit_is_drawn_from_only_if_every_arm_reproduces() -> None:
  """A refit off by more than the tolerance anywhere must fail its arm.

  The panel draws from the refitted copulas as if they were the stored
  ones, so a single point off by more than the tolerance, in the joint or
  the copula log ratio, fails the arm even where the means agree; an arm
  the stored table lacks fails too, rather than being skipped.
  """
  rng = np.random.default_rng(0)
  joint, copula = rng.normal(size=(2, 30)), rng.normal(size=(2, 30))
  stored = _pointwise(joint, copula)
  gaps = tau_figure.refit_gaps(cast("Any", Refit(joint + 1e-5, copula)), stored)
  assert gaps["passed"].all()
  assert gaps.set_index("decomposition").loc["chain", "members"] == 2
  off = copula.copy()
  off[1, 3] += 0.01
  off[1, 4] -= 0.01
  failed = tau_figure.refit_gaps(cast("Any", Refit(joint, off)), stored)
  chain = failed.set_index("decomposition").loc["chain"]
  assert chain["member_mean_gap"] == pytest.approx(0.0, abs=1e-12)
  assert not chain["passed"]
  lacking = stored[stored["decomposition"] != "chain"]
  missing = tau_figure.refit_gaps(cast("Any", Refit(joint, copula)), lacking)
  assert not missing.set_index("decomposition").loc["chain", "passed"]


class OrderedMember(Member):
  """A vine member with four removal orders; order ``j`` shifts rho by j."""

  def __init__(self, pair: tuple[int, int]) -> None:
    super().__init__(pair, rho=0.0)
    self.picked: list[torch.Tensor] = []

  def removal_orders(self) -> list[list[int]]:
    return [[1, 2, 3]] * 4

  def order_inverse_rosenblatt(
    self,
    w: torch.Tensor,
    /,
    *,
    orders: torch.Tensor,
    x: torch.Tensor | None = None,
  ) -> torch.Tensor:
    self.picked.append(orders.clone())
    return _gaussian(w, 0.2 * orders.to(torch.float64), self.pair)


def test_a_vine_drawn_along_its_orders_picks_one_per_draw() -> None:
  """Each draw must take the order ``floor(k v)`` of its own uniform ``v``.

  The draws have the density averaged over the orders only if each order is
  picked with probability ``1 / k``, independently of the member; reading
  the sampler's order alone would give the one-direction vine's draws
  under the averaged vine's name.
  """
  member = OrderedMember((0, 1))
  levels = torch.full((4, 3), 0.5, dtype=torch.float64)
  orders = np.array([0.0, 0.3, 0.6, 0.99])
  tau_figure.mixture_draws([member], levels, np.zeros(4), orders=orders)
  torch.testing.assert_close(member.picked[0], torch.tensor([0, 1, 2, 3]))
  assert not member.seen
  with pytest.raises(ValueError, match="one row per draw"):
    tau_figure.mixture_draws([member], levels, np.zeros(4), orders=orders[:2])


def test_the_series_panel_draws_an_ordered_vine_on_the_mixtures_days() -> None:
  """The vine along its orders must be drawn on the mixtures' days.

  It is read beside the chain day by day, so it must be drawn on the same
  days, from the same levels, under its own name; every order must be
  reached over the draws.
  """
  first, steps = 100, 15
  x = torch.arange(first + steps, dtype=torch.float64).reshape(-1, 1)
  member = OrderedMember((0, 1))
  panel = tau_figure.panel_s3(
    SeriesLaw(first + steps),
    {},
    {},
    x=x,
    test_rows=np.arange(first, first + steps),
    n_draws=200,
    n_truth=500,
    ordered={"vine-orders": [member]},
  )
  vine = panel.frame[panel.frame["estimator"] == "vine-orders"]
  assert vine["day"].tolist() == [0, 7, 14]
  assert set(torch.cat(member.picked).tolist()) == {0, 1, 2, 3}
