"""TimesFM 3 queries keep historical and future covariates separate."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from npcc import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  create_backend,
)
from npcc.core.backends._history import OneStepMargin

if TYPE_CHECKING:
  from collections.abc import Iterator
  from pathlib import Path


def _checkpoint(path: Path, levels: np.ndarray) -> None:
  (path / "config.json").write_text(json.dumps({"quantiles": levels.tolist()}))
  (path / "model.safetensors").touch()


@contextlib.contextmanager
def _fake_module(
  monkeypatch: pytest.MonkeyPatch, forecaster: type
) -> Iterator[None]:
  fake = ModuleType("timesfm3")
  monkeypatch.setattr(fake, "TimesFM3Forecaster", forecaster, raising=False)
  monkeypatch.setitem(sys.modules, "timesfm3", fake)
  name = "npcc.core.backends.timesfm"
  monkeypatch.delitem(sys.modules, name, raising=False)
  try:
    yield
  finally:
    sys.modules.pop(name, None)


def test_known_and_historical(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A trailing missing PIT must not be interpolated from the query itself."""
  levels = np.arange(1, 10) / 10
  _checkpoint(tmp_path, levels)
  loads = []
  scenarios = []

  class Fake:
    global_context = 4
    config = SimpleNamespace(quantiles=levels.tolist())

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> Fake:
      assert kwargs["local_files_only"] is True
      loads.append(path)
      return cls()

    def predict_batch(
      self,
      *,
      contexts: list[np.ndarray],
      past_only_covariates: list[np.ndarray],
      past_future_covariates: list[np.ndarray],
      **kwargs: object,
    ) -> Iterator[SimpleNamespace]:
      assert kwargs["horizon"] == 1
      assert kwargs["return_quantiles"] is True
      for ctx, past, known in zip(
        contexts, past_only_covariates, past_future_covariates, strict=True
      ):
        offset = 1 if known[0, -1] == 6 else 0
        np.testing.assert_equal(ctx, np.array([2, np.nan, 4, np.nan]) + offset)
        history = np.array([[2, 3, 4, 4]]) + offset
        np.testing.assert_equal(past, history * 10)
        np.testing.assert_equal(known[:, :-1], history)
        scenarios.append(known[0, -1])
        yield SimpleNamespace(quantiles=(levels + known[0, -1])[None])

  fake = ModuleType("timesfm3")
  monkeypatch.setattr(fake, "TimesFM3Forecaster", Fake, raising=False)
  monkeypatch.setitem(sys.modules, "timesfm3", fake)
  name = "npcc.core.backends.timesfm"
  monkeypatch.delitem(sys.modules, name, raising=False)
  try:
    margin = create_backend(
      "timesfm",
      transform="identity",
      device="cpu",
      eps=1e-6,
      batch_size=2,
      quantile_table_config=QuantileTableConfig(smoothing=0),
      backend_kwargs={
        "model_path": str(tmp_path),
        "history_columns": 1,
        "context_length": 4,
      },
    )
    y = torch.tensor([1.0, 2.0, torch.nan, 4.0, torch.nan])
    margin.fit(y, x=torch.stack([y, y * 10], 1))
    query = torch.tensor([[9.0, 0.0], [8.0, 0.0], [9.0, 0.0], [7.0, 0.0]])
    probabilities = torch.full((4,), 0.8, dtype=torch.float64)
    answer = margin.icdf(probabilities, x=query)
    torch.testing.assert_close(answer, query[:, 0].double() + 0.8)
    torch.testing.assert_close(margin.cdf(answer, x=query), probabilities)
    assert loads == [str(tmp_path)]
    np.testing.assert_array_equal(sorted(scenarios), [7, 8, 9])
    assert isinstance(margin, OneStepMargin)
    targets = torch.stack((y, y + 1))
    features = torch.stack((targets, targets * 10), dim=-1)
    future = torch.tensor([[8.0, 0.0], [6.0, 0.0]])
    results = margin.forecast_windows(targets, features, future)
    torch.testing.assert_close(results[:, 4], future[:, 0].double() + 0.5)
    with pytest.raises(ValueError, match="placeholders"):
      margin.icdf(probabilities, x=query + 1)
  finally:
    sys.modules.pop(name, None)


def test_weights_load_once(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Margins with different batch sizes must share one load of the weights.

  The batch size once keyed a one-entry cache, so a vine alternating between
  its margins and its pairs reloaded the checkpoint at every switch. Reading
  the native levels must not load the model at all.
  """
  levels = np.arange(1, 10) / 10
  _checkpoint(tmp_path, levels)
  loads = []
  batches = []

  class Fake:
    global_context = 64

    def __init__(self) -> None:
      self.config = SimpleNamespace(
        quantiles=levels.tolist(), per_core_batch_size=4
      )

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> Fake:
      assert "per_core_batch_size" not in kwargs
      loads.append(path)
      return cls()

    def predict_batch(
      self, *, contexts: list[np.ndarray], **kwargs: object
    ) -> Iterator[SimpleNamespace]:
      batches.append((len(contexts), self.config.per_core_batch_size))
      for _ in contexts:
        yield SimpleNamespace(quantiles=levels[None])

  def margin(batch_size: int) -> OneStepMargin:
    out = create_backend(
      "timesfm",
      transform="identity",
      quantile_table_config=QuantileTableConfig(),
      eps=1e-6,
      device="cpu",
      batch_size=batch_size,
      backend_kwargs={"model_path": str(tmp_path), "context_length": 4},
    )
    assert isinstance(out, OneStepMargin)
    return out

  with _fake_module(monkeypatch, Fake):
    y = torch.arange(6, dtype=torch.float64)
    x = torch.zeros(6, 1)
    first, second = margin(2).fit(y, x=x), margin(3).fit(y, x=x)
    torch.testing.assert_close(
      first._native_levels(y), torch.tensor(levels, dtype=torch.float64)
    )
    assert loads == []
    query = torch.zeros(5, 1)
    query[:, 0] = torch.arange(5)
    # A fresh query each time, so no call is answered by a margin's last table.
    for i, model in enumerate((first, second, first, second)):
      model.cdf(torch.zeros(5), x=query + 10 * i)
    assert loads == [str(tmp_path)]
    assert batches == [(2, 2), (2, 2), (1, 1), (3, 3), (2, 2)] * 2


def test_checkpoint_pair() -> None:
  """Verify that a local TimesFM checkpoint can condition both PIT directions."""
  path = os.environ.get("NPCC_TIMESFM_CHECKPOINT")
  if not path:
    pytest.skip("Set NPCC_TIMESFM_CHECKPOINT to run a local CPU checkpoint")
  pytest.importorskip("timesfm3")
  gen = torch.Generator().manual_seed(7)
  history = torch.rand((64, 2), generator=gen).clamp(0.01, 0.99)
  history[-1] = torch.nan
  cov = torch.randn((64, 3), generator=gen)
  controls = FitControlsRosenblattBicop(
    backend="timesfm",
    backend_kwargs={
      "model_path": path,
      "context_length": 64,
      "history_columns": 2,
    },
    feature_transform="logit",
    batch_size=2,
  )
  pair = RosenblattBicop.from_data(history, controls, x=cov)
  uv = torch.tensor([[0.2, 0.5], [0.8, 0.5], [0.4, 0.2]])
  x = torch.zeros(3, 3)
  density = pair.pdf(uv, x=x)
  assert torch.isfinite(density).all() and (density > 0).all()
  h = pair.hfunc1(uv, x=x)
  assert abs(float(h[0] - h[1])) > 1e-6
