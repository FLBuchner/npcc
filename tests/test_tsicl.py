"""One-step TS-ICL scenarios share verified history and a single checkpoint."""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
import torch

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  create_backend,
)
from npcc.core.backends._history import OneStepMargin

if TYPE_CHECKING:
  from pathlib import Path


def _margin(path: str) -> ConditionalMargin:
  return create_backend(
    "tsicl",
    transform="identity",
    quantile_table_config=QuantileTableConfig(smoothing=0),
    eps=1e-6,
    device="cpu",
    batch_size=2,
    backend_kwargs={
      "model_path": path,
      "context_length": 4,
      "history_columns": 1,
    },
  )


def test_one_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Conditioning scenarios must share a past without reading future responses."""
  loads = []
  calls = []
  path = tmp_path / "model.ckpt"
  path.touch()

  class Fake:
    max_context_length = 4

    def __init__(self, **kwargs: object) -> None:
      assert kwargs["allow_auto_download"] is False
      assert kwargs["nan_fill"] == "batch"
      loads.append(kwargs["model_path"])

    def forecast(
      self,
      *,
      inputs: torch.Tensor,
      covars: torch.Tensor,
      quantile_levels: list[float],
      **kwargs: object,
    ) -> tuple[None, torch.Tensor]:
      assert kwargs["prediction_length"] == 1
      assert kwargs["allow_covar_forecast"] is False
      assert kwargs["allow_auto_complete"] is False
      assert covars[:, -1, -1].isnan().all()
      calls.append((inputs, covars))
      p = inputs.new_tensor(quantile_levels)
      assert len(p) == 99
      values = covars[:, -1, 0, None] + torch.special.ndtri(p)
      assert isinstance(values, torch.Tensor)
      return None, values[:, None, None, :]

  fake = ModuleType("tsicl")
  monkeypatch.setattr(fake, "TSICL", Fake, raising=False)
  monkeypatch.setitem(sys.modules, "tsicl", fake)
  name = "npcc.core.backends.tsicl"
  monkeypatch.delitem(sys.modules, name, raising=False)
  try:
    importlib.import_module(name)
    y = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, torch.nan])
    x = torch.stack([y, y + 1], dim=1)
    margin = _margin(str(path)).fit(y, x=x)
    y[3] = 11
    query = torch.tensor([[3.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
    p = torch.full((4,), 0.5)
    medians = margin.icdf(p, x=query)
    torch.testing.assert_close(medians, query[:, 0].double())
    torch.testing.assert_close(margin.cdf(medians, x=query), p.double())
    # Relabeling the native 1% and 99% knots on a normal grid would still
    # reproduce each median but change this off-center quantile.
    upper = margin.icdf(torch.full_like(p, 0.9), x=query)
    torch.testing.assert_close(upper, medians + 1.2815515655, atol=1e-6, rtol=0)
    assert len(calls) == 2
    for target, features in calls:
      torch.testing.assert_close(
        target,
        torch.tensor([3.0, 4.0, 5.0, torch.nan]).expand_as(target),
        equal_nan=True,
      )
      torch.testing.assert_close(
        features[:, :-1], x[-4:].expand_as(features[:, :-1]), equal_nan=True
      )
    assert isinstance(margin, OneStepMargin)
    targets = torch.stack((y, y + 20))
    histories = torch.stack((x, x + 20))
    result = margin.forecast_windows(targets, histories, query[:2])
    torch.testing.assert_close(result[:, 49], query[:2, 0].double())
    assert len(calls) == 3
    torch.testing.assert_close(calls[-1][0], targets[:, -4:], equal_nan=True)
    torch.testing.assert_close(
      calls[-1][1][:, :-1], histories[:, -4:], equal_nan=True
    )
    with pytest.raises(ValueError, match="aligned"):
      margin.forecast_windows(targets, histories[:1], query[:2])
    targets[0, -1] = 3
    histories[0, -1] = 1
    with pytest.raises(ValueError, match="matching missing slots"):
      margin.forecast_windows(targets, histories, query[:2])
    other = _margin(str(path)).fit(y, x=x)
    other.icdf(p, x=query)
    assert loads == [path]
    with pytest.raises(ValueError, match="placeholders"):
      margin.icdf(p, x=query + 1)
    with pytest.raises(TypeError, match="context_length"):
      create_backend(
        "tsicl",
        transform="identity",
        quantile_table_config=QuantileTableConfig(),
        eps=1e-6,
        device="cpu",
        batch_size=None,
        backend_kwargs={"model_path": str(path)},
      )
    with pytest.raises(ValueError, match="two finite"):
      margin.fit(y[-2:], x=x[-2:])
    with pytest.raises(ValueError, match="observed"):
      margin.fit(y, x=x.roll(-1, 0))
  finally:
    sys.modules.pop(name, None)


def test_checkpoint_pair() -> None:
  """A masked date and past-only channels must work in both PIT directions."""
  path = os.environ.get("NPCC_TSICL_CHECKPOINT")
  if not path:
    pytest.skip("Set NPCC_TSICL_CHECKPOINT to run a local CPU checkpoint")
  pytest.importorskip("tsicl")
  gen = torch.Generator().manual_seed(7)
  history = torch.rand((32, 2), generator=gen).clamp(0.01, 0.99)
  history[-1] = torch.nan
  cov = torch.randn((32, 3), generator=gen)
  controls = FitControlsRosenblattBicop(
    backend="tsicl",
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


@pytest.mark.parametrize("backend", ["tsicl", "timesfm"])
def test_checkpoint_windows(backend: str) -> None:
  """Batch neighbors must not change the prediction for a masked history."""
  path = os.environ.get(f"NPCC_{backend.upper()}_CHECKPOINT")
  if not path:
    pytest.skip("Set a local checkpoint to compare batched forecasts")
  pytest.importorskip("tsicl" if backend == "tsicl" else "timesfm3")
  margin = create_backend(
    backend,
    transform="identity",
    device="cpu",
    eps=1e-6,
    batch_size=2,
    quantile_table_config=QuantileTableConfig(smoothing=0),
    backend_kwargs={
      "model_path": path,
      "context_length": 64,
      "history_columns": 1,
    },
  )
  assert isinstance(margin, OneStepMargin)
  gen = torch.Generator().manual_seed(7)
  targets = torch.randn((2, 64), generator=gen)
  features = torch.randn((2, 64, 3), generator=gen)
  queries = torch.randn((2, 3), generator=gen)
  queries[:, -1] = 0
  targets[:, [10, -1]] = torch.nan
  features[:, [10, -1]] = torch.nan
  joint = margin.forecast_windows(targets, features, queries)
  separate = torch.cat(
    [
      margin.forecast_windows(y[None], x[None], q[None])
      for y, x, q in zip(targets, features, queries, strict=True)
    ]
  )
  torch.testing.assert_close(joint, separate, rtol=1e-4, atol=1e-4)
