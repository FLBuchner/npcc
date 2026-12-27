"""``scripts/paper/pilot_s3_tabular/pilot.py``: S3's copula step, tabular.

The script is not a package module, so it is loaded with :mod:`runpy`. The
covariates are rebuilt from the real seasonal DGP, which is cheap; every
regression is the hermetic ``linear-gaussian`` backend.
"""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import pyvinecopulib as pv
import torch

from npcc.core import FitControlsRosenblattVinecop, Transform, draw_orders
from npcc.experiments.constant import log_mean_exp, structure_json
from npcc.experiments.study.config import (
  DgpSpec,
  ForecastingSpec,
  StudyConfig,
)
from npcc.experiments.study.runner import resolve_cells

SCRIPT = (
  Path(__file__).resolve().parents[2]
  / "scripts/paper/pilot_s3_tabular/pilot.py"
)
PILOT: dict[str, Any] = runpy.run_path(str(SCRIPT))
TEST_STEPS = 20
CPU = torch.device("cpu")


def _controls(feature_transform: Transform) -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend="linear-gaussian",
    transform="probit",
    feature_transform=feature_transform,
    device="cpu",
    pit_folds=5,
  )


def _config(d: int) -> StudyConfig:
  return StudyConfig(
    name="s3-pilot-unit",
    settings=("forecasting",),
    dims=(d,),
    ns=(120,),
    reps=1,
    backends=("timesfm",),
    dgps=(DgpSpec("seasonal", "seasonal"),),
    forecasting=ForecastingSpec(context_lengths=(365,), test_steps=TEST_STEPS),
    device="cpu",
  )


def _stored(
  x: np.ndarray,
  rows: np.ndarray,
  joint: np.ndarray,
  copula: np.ndarray,
  u_true: np.ndarray,
) -> Any:
  """What a cell would have stored for this design, its PITs the true ones."""
  t, d = x.shape[0], u_true.shape[1]
  u = np.full((t, d), 0.5)
  u[rows] = u_true
  points = pd.DataFrame({"test_index": np.arange(len(rows))})
  for j in range(x.shape[1]):
    points[f"x{j + 1}"] = x[rows, j]
  for j in range(d):
    points[f"u_{j}"] = u_true[:, j]
  points["margin_logpdf"] = 0.0
  points["true_logpdf"] = joint
  points["true_copula_logpdf"] = copula
  return PILOT["Stored"](
    u=u,
    x=x.copy(),
    u_test=u_true.copy(),
    margin_logs=np.zeros((len(rows), d)),
    test_rows=rows.copy(),
    rng_cpu=torch.get_rng_state().numpy(),
    rng_cuda=np.zeros(0, np.uint8),
    v_fitted=u.copy(),
    v_true=u.copy(),
    u_true=u.copy(),
    recal_test_rows=rows.copy(),
    points=points,
    recal_fitted=np.zeros(len(rows)),
    recal_true=np.zeros(len(rows)),
    orders=[],
    structures=[],
  )


@pytest.mark.parametrize("d", [3, 5])
def test_the_rebuilt_covariates_must_be_the_stored_ones(d: int) -> None:
  """A design rebuilt off by one day, or from another seed, must be refused.

  The covariates are drawn again from the cell's series, not read from the
  cell, so a wrong base seed, configuration or row alignment would pair each
  stored PIT with another day's forecast and phase and still fit. The check
  must pass on the design the cell was run with and fail on either fault.
  """
  config = _config(d)
  (cell,) = resolve_cells(config, 317)
  design = PILOT["rebuild_design"](config, cell, 317)
  stored = _stored(*design)
  gaps = PILOT["check_design"](stored, *design)
  assert max(gaps.values()) == 0.0
  x = design[0]
  shifted = (np.roll(x, 1, axis=0), *design[1:])
  with pytest.raises(ValueError, match="must match the stored cell"):
    PILOT["check_design"](stored, *shifted)
  other = PILOT["rebuild_design"](config, cell, 318)
  with pytest.raises(ValueError, match="must match the stored cell"):
    PILOT["check_design"](stored, *other)


@pytest.mark.parametrize("d", [3, 5])
def test_lag_features_hold_only_earlier_days(d: int) -> None:
  """Day ``t``'s lag block ``k`` must be day ``t - k``'s PITs, never day ``t``'s.

  An off-by-one shift would hand version ``b`` the very PITs whose density
  it scores, or misalign every lag; a block laid out by the wrong ``d``
  would mix variables of different days.
  """
  t = 30
  u = np.arange(t * d, dtype=np.float64).reshape(t, d)
  u[12] = np.nan
  lags = PILOT["lag_features"](u, 7)
  assert lags.shape == (t, 7 * d)
  for row in range(t):
    for k in range(1, 8):
      block = lags[row, (k - 1) * d : k * d]
      if row - k < 0:
        assert np.isnan(block).all()
      else:
        np.testing.assert_array_equal(block, u[row - k])
  # The day with no PITs leaves the next seven days without a full set.
  assert all(np.isnan(lags[r]).any() for r in range(13, 20))
  assert not np.isnan(lags[20]).any()


def _synthetic(d: int, t: int, n_test: int, k: int) -> Any:
  """A stored cell at ``d`` with dependent PITs and a 10-day warm-up."""
  gen = np.random.default_rng(0)
  x = gen.normal(size=(t, d + 1))
  z = gen.normal(size=(t, d)) + 0.7 * x[:, [0]]
  z[:, 1:] += 0.6 * z[:, [0]]
  u = torch.special.ndtr(torch.as_tensor(z / z.std(axis=0))).numpy()
  u[:10] = np.nan
  rows = np.arange(t - n_test, t)
  stored = _stored(x, rows, np.zeros(n_test), np.zeros(n_test), u[rows].copy())
  structures = [
    structure_json(pv.RVineStructure.sample(d, seeds=[j])) for j in range(3)
  ]
  v = u.copy()
  v[:20] = np.nan
  return replace(
    stored,
    u=u,
    v_fitted=v,
    v_true=u.copy(),
    u_true=u.copy(),
    orders=[list(o) for o in draw_orders(d, list(range(k)))],
    structures=structures,
  )


@pytest.mark.usefixtures("register_linear_gaussian_backend")
def test_every_arm_is_fitted_at_d_5() -> None:
  """At ``d = 5`` every arm must have ``d - 1`` factors and its own rows.

  The confirmation on S3 at ``d = 5`` runs this script unchanged, so a
  width or a factor count fixed at ``d = 3`` would fail there or, worse,
  score the wrong factors. Version ``b`` must lose exactly the seven days
  whose lags are incomplete, and each day's composed density must be the
  recalibration's times the log-mean-exp of the members' factor sums.
  """
  d, t, n_test, k = 5, 260, 40, 3
  stored = _synthetic(d, t, n_test, k)
  fitted, recal, info = PILOT["run_cell"](
    stored, stored.x, _controls("probit"), CPU, _controls("identity")
  )
  rows = info["train_rows"]
  assert rows["a"] == t - n_test - 10
  assert rows["b"] == rows["a"] - 7
  assert rows["stored_v"] == t - n_test - 20
  for version in PILOT["VERSIONS"]:
    arm = fitted[PILOT["arm_name"](version)]
    assert arm.fitted.shape == (k, d - 1, n_test)
    assert np.isfinite(arm.fitted).all() and np.isfinite(arm.true).all()
    assert arm.variables == [o[1:] for o in stored.orders]
  assert recal["fitted"].shape == (d, n_test)
  assert fitted["constant-recal-vine-tabpfn"].fitted.shape == (3, 1, n_test)
  # With Z and without, the chains must differ: Z reaches the factors.
  a, c = fitted["pilot-a"].fitted, fitted["pilot-c"].fitted
  assert np.abs(a - c).max() > 1e-3
  days = PILOT["compose"](stored, fitted, recal)
  got = days[days["arm"] == "pilot-d-tabpfn"]["logpdf"].to_numpy()
  chain = fitted["pilot-d-tabpfn"].fitted.sum(axis=1)
  expected = recal["fitted"].sum(axis=0) + log_mean_exp(chain)
  np.testing.assert_allclose(got, expected)
  factors = PILOT["factor_table"](fitted, recal)
  assert set(factors["arm"]) == {*fitted, "recal-tabpfn"}
  assert (
    len(factors)
    == n_test
    * sum(f.fitted.shape[0] * f.fitted.shape[1] for f in fitted.values())
    + n_test * d
  )


@pytest.mark.usefixtures("register_linear_gaussian_backend")
def test_raw_versions_change_only_the_chains_feature_transform() -> None:
  """S1's identity features must reach the raw chains and nothing else.

  The decisive version reads S1's controls unchanged. Fitted with the
  probit controls by mistake, it would equal ``d-tabpfn``; and since the
  recalibration has no copula score among its features, its ``V``, its
  density and both constant copulas on ``V`` must be the same whichever
  controls the chains read, or the raw and probit versions would not share
  their references.
  """
  stored = _synthetic(3, 220, 30, 3)
  raw = list(PILOT["RAW_VERSIONS"])
  fitted, recal, _ = PILOT["run_cell"](
    stored, stored.x, _controls("probit"), CPU, _controls("identity")
  )
  alone, recal_alone, _ = PILOT["run_cell"](
    stored, stored.x, _controls("probit"), CPU, _controls("identity"), raw
  )
  assert set(alone) == {
    *(PILOT["arm_name"](v) for v in raw),
    "constant-recal-vine-tabpfn",
    "constant-recal-gaussian-tabpfn",
  }
  for name in ("fitted", "true"):
    np.testing.assert_array_equal(recal[name], recal_alone[name])
  for arm in alone:
    np.testing.assert_array_equal(fitted[arm].fitted, alone[arm].fitted)
    np.testing.assert_array_equal(fitted[arm].true, alone[arm].true)
  for version in ("d-tabpfn", "e-tabpfn"):
    probit = fitted[PILOT["arm_name"](version)].fitted
    identity = fitted[PILOT["arm_name"](f"{version}-raw")].fitted
    assert np.abs(probit - identity).max() > 1e-3
  with pytest.raises(ValueError, match="raw_controls"):
    PILOT["run_cell"](stored, stored.x, _controls("probit"), CPU, None, raw)


def test_a_second_run_adds_only_the_arms_the_first_lacks(
  tmp_path: Path,
) -> None:
  """The raw run's arms must join the first run's, and only when finished.

  The raw run refits the recalibration and its constant copulas; read from
  it, they would replace the first run's in the table. A table read while
  the second run is partial would mix finished and missing series.
  """
  first = pd.DataFrame(
    {"cell": ["k1", "k1"], "arm": ["pilot-a", "recal-tabpfn"], "value": [1, 2]}
  )
  cell = tmp_path / "cells" / "k1"
  cell.mkdir(parents=True)
  pd.DataFrame(
    {
      "cell": ["k1", "k1"],
      "arm": ["recal-tabpfn", "pilot-d-tabpfn-raw"],
      "value": [9, 3],
    }
  ).to_csv(cell / "scores.csv", index=False)
  with pytest.raises(ValueError, match="must have finished every cell"):
    PILOT["added_scores"](first, tmp_path, ["k1"])
  (cell / "DONE").touch()
  added = PILOT["added_scores"](first, tmp_path, ["k1"])
  values = dict(zip(added["arm"], added["value"], strict=True))
  assert values == {"pilot-a": 1, "recal-tabpfn": 2, "pilot-d-tabpfn-raw": 3}


def _rule_table(
  version: str, means: dict[str, float], units: int = 10
) -> pd.DataFrame:
  return pd.DataFrame(
    [
      {
        "d": 5,
        "backend": "timesfm",
        "context_length": "pooled",
        "metric": "kl",
        "quantity": f"pilot-{version} - {ref}",
        "units": units,
        "mean": mean,
        "se": 0.01,
      }
      for ref, mean in means.items()
    ]
  )


@pytest.mark.parametrize("name", ["decides", "varying dependence"])
def test_a_decision_line_needs_every_reference_beaten(name: str) -> None:
  """A line must hold only when every reference loses by over 2 SE.

  Read with the wrong sign, off another version's rows, or with one
  reference left out, the line would report a win the table does not show;
  an entry short of series must not pass as decided.
  """
  version, refs = PILOT["RULES"][name]
  assert version == "d-tabpfn-raw"
  assert len(refs) == (3 if name == "decides" else 4)
  decide = PILOT["decision"]
  win = dict.fromkeys(refs, -0.05)
  line = decide(_rule_table(version, win), 10, name, version, refs)
  assert f"({name}) HOLDS" in line
  close = {**win, refs[2]: -0.015}
  line = decide(_rule_table(version, close), 10, name, version, refs)
  assert "FAILS" in line
  lose = dict.fromkeys(refs, 0.05)
  assert "FAILS" in decide(_rule_table(version, lose), 10, name, version, refs)
  short = _rule_table(version, win, units=9)
  assert "INCOMPLETE" in decide(short, 10, name, version, refs)
  other = _rule_table("a", win)
  assert "INCOMPLETE" in decide(other, 10, name, version, refs)


def test_each_recalibration_pairs_its_chain_with_and_without_z() -> None:
  """``d - e`` must pair each version with its own recalibration's.

  Paired across recalibrations, the difference would mix the effect of
  ``Z`` with that of the recalibration; with the sign reversed, a version
  helped by ``Z`` would read as hurt. Pooled over ``L``, each series must
  average its two lengths before the mean over series.
  """
  arms = {
    "pilot-d-stored": 1.0,
    "pilot-e-stored": 1.5,
    "pilot-d-tabpfn": 0.2,
    "pilot-e-tabpfn": 0.3,
  }
  rows = [
    {
      "setting": "forecasting",
      "dgp": "seasonal",
      "d": 5,
      "n": 1460,
      "rep": rep,
      "backend": "timesfm",
      "pit_folds": 5,
      "context_length": length,
      "native_levels": "native",
      "metric": "kl",
      "n_test": 365,
      "arm": arm,
      "value": value + (0.01 * rep if arm == "pilot-d-tabpfn" else 0.0),
    }
    for rep in range(3)
    for length in (365, 730)
    for arm, value in arms.items()
  ]
  table = PILOT["paired_table"](pd.DataFrame(rows))
  got = table.set_index(["quantity", "context_length"])
  stored = "pilot-d-stored - pilot-e-stored"
  tabpfn = "pilot-d-tabpfn - pilot-e-tabpfn"
  assert got.loc[(stored, "365"), "mean"] == pytest.approx(-0.5)
  assert got.loc[(tabpfn, "365"), "mean"] == pytest.approx(-0.09)
  assert got.loc[(tabpfn, "pooled"), "mean"] == pytest.approx(-0.09)
  assert got.loc[(tabpfn, "pooled"), "se"] == pytest.approx(0.01 / 3**0.5)
  assert got.loc[(stored, "pooled"), "units"] == 3


def test_a_structure_lists_every_edge_with_its_conditioning_set() -> None:
  """The edge list must be the vine's own, tree by tree.

  Read off the matrix with the order reversed or the trees misaligned, the
  supplement would name another vine than the one each test fitted; the
  edges are checked against pyvinecopulib's own listing of the same
  structure.
  """
  structure = pv.RVineStructure.sample(5, seeds=[1])
  text = PILOT["edge_list"](structure_json(structure))
  edges = text.split("; ")
  assert len(edges) == 10
  listed = str(pv.Vinecop.from_structure(structure)).splitlines()[2:]
  for edge, line in zip(edges, listed, strict=True):
    pair, _, given = edge.partition("|")
    fields = line.split()
    a, b = (int(v) for v in pair.split(","))
    assert [fields[2].rstrip(","), fields[3]] == [str(a), str(b)]
    tree = int(fields[0])
    if tree > 1:
      expected = sorted(int(v.rstrip(",")) for v in fields[4 : 4 + tree - 1])
      assert sorted(int(v) for v in given.split(",")) == expected
    else:
      assert given == ""
