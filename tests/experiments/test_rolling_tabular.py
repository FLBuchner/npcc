"""Verification cutoffs for the rolling tabular references."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch

from npcc.experiments.application.data import (
  CaseSelection,
  load_station,
  write_synthetic,
)
from npcc.experiments.application.rolling import fit_margins
from npcc.experiments.application.rolling_data import RollingConfig, daily_cases
from npcc.experiments.application.rolling_scores import DERIVED, MODELED

if TYPE_CHECKING:
  from pathlib import Path


@pytest.mark.parametrize("backend", ["emos", "tabpfn"])
def test_tabular_cutoff(
  backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A pending measurement must never change the next day's forecast."""
  selection = CaseSelection(
    train=(dt.date(2020, 12, 1), dt.date(2020, 12, 31)),
    test=(dt.date(2021, 1, 1), dt.date(2021, 1, 2)),
    min_cases=2,
  )
  write_synthetic(
    tmp_path,
    n_stations=1,
    start=selection.train[0],
    end=selection.test[1],
    measured=True,
  )
  path = tmp_path / "tabpfn.ckpt"
  path.touch()
  cfg = RollingConfig(
    data_dir=tmp_path,
    model_path=None if backend == "emos" else path,
    selection=selection,
    backend=backend,
    copula_backend="tabpfn",
    copula_model_path=path,
    min_history=26,
    context_length=30,
  )
  data = load_station(tmp_path, 0, selection, sha256=None)
  cases = daily_cases(data, cfg, MODELED + DERIVED)
  counts = []

  class Fake:
    model_path = None
    center: float

    @classmethod
    def create_default_for_version(
      cls, version: object, **kwargs: object
    ) -> Fake:
      assert kwargs["model_path"] == str(path)
      assert kwargs["n_estimators"] == 1
      return cls()

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> None:
      assert x.shape == (len(y), cases.x.shape[1])
      counts.append(len(y))
      self.center = float(y.mean())

    def predict(
      self, x: torch.Tensor, *, output_type: str, quantiles: list[float]
    ) -> list[np.ndarray]:
      assert output_type == "quantiles"
      levels = torch.tensor(quantiles, dtype=torch.float64)
      scores = torch.special.ndtri(levels)
      return [np.full(len(x), self.center + float(z)) for z in scores]

  monkeypatch.setattr(
    "npcc.core.backends.tabpfn_quantile.TabPFNRegressor", Fake
  )
  fit_margins(cases, tmp_path)
  if backend == "tabpfn":
    assert counts == [n for n in (26, 27, 28, 29, 29, 29) for _ in range(3)]
  scores = pd.read_parquet(tmp_path / "margins.parquet")
  assert len(scores) == 6 and set(scores.variable) == set(MODELED)
  alt = tmp_path / "changed"
  alt.mkdir()
  y = cases.y.copy()
  y[-2, 0] += 2
  fit_margins(replace(cases, y=y), alt)
  with (
    np.load(tmp_path / "predictions.npz") as original,
    np.load(alt / "predictions.npz") as changed,
  ):
    assert np.isnan(original["pits"][:27]).all()
    assert np.isfinite(original["pits"][27:]).all()
    assert original["quantiles"].shape == (33, 199, 3)
    np.testing.assert_array_equal(original["quantiles"], changed["quantiles"])
    np.testing.assert_array_equal(original["logpdf"][-1], changed["logpdf"][-1])
