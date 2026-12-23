"""Timestral forecasts read its 21 native levels and split its covariates."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import pytest
import torch

from npcc import QuantileTableConfig, create_backend
from npcc.core.backends._history import OneStepMargin

if TYPE_CHECKING:
  from collections.abc import Iterator
  from pathlib import Path

LEVELS = (0.01, *(i / 20 for i in range(1, 20)), 0.99)
PHI, BETA = 0.6, 0.5


class FakeForecaster:
  """A Gaussian AR(1) in the shape of ``timestral.TimestralForecaster``.

  It forecasts ``Normal(phi * z_last + beta * k, 1)``, with ``z_last`` the
  last observed target of each window and ``k`` the first known covariate at
  the forecast step, and records every call's arguments.
  """

  loads: ClassVar[list[str]] = []
  calls: ClassVar[list[dict[str, object]]] = []
  quantile_levels = LEVELS

  @classmethod
  def from_pretrained(
    cls, path: str, *, device: str, local_files_only: bool
  ) -> FakeForecaster:
    assert local_files_only is True
    cls.loads.append(path)
    return cls()

  def forecast(
    self,
    context: torch.Tensor,
    *,
    prediction_length: int,
    past_covariates: torch.Tensor | None,
    known_covariates: torch.Tensor | None,
    clip_nonnegative: bool,
  ) -> SimpleNamespace:
    assert prediction_length == 1
    assert clip_nonnegative is False
    self.calls.append(
      {"context": context, "past": past_covariates, "known": known_covariates}
    )
    observed = context.isfinite()
    last = (observed * torch.arange(context.shape[1])).argmax(1)
    mean = PHI * context[torch.arange(len(context)), last].double()
    if known_covariates is not None:
      mean = mean + BETA * known_covariates[:, 0, -1].double()
    scores = torch.special.ndtri(torch.tensor(LEVELS, dtype=torch.float64))
    q = mean[:, None] + scores
    return SimpleNamespace(quantiles=q[:, None, None, :])


@contextlib.contextmanager
def _fake_timestral(
  monkeypatch: pytest.MonkeyPatch, path: Path, maximum: int = 64
) -> Iterator[None]:
  (path / "config.json").write_text(
    json.dumps({"quantile_knots": list(LEVELS), "context_length": maximum})
  )
  (path / "model.safetensors").touch()
  FakeForecaster.loads = []
  FakeForecaster.calls = []
  fake = ModuleType("timestral")
  monkeypatch.setattr(
    fake, "TimestralForecaster", FakeForecaster, raising=False
  )
  monkeypatch.setitem(sys.modules, "timestral", fake)
  name = "npcc.core.backends.timestral"
  monkeypatch.delitem(sys.modules, name, raising=False)
  try:
    yield
  finally:
    sys.modules.pop(name, None)


def _margin(
  path: Path,
  *,
  context_length: int = 8,
  history_columns: int = 1,
  batch_size: int = 16,
) -> OneStepMargin:
  margin = create_backend(
    "timestral",
    transform="identity",
    quantile_table_config=QuantileTableConfig(),
    eps=1e-6,
    device="cpu",
    batch_size=batch_size,
    backend_kwargs={
      "model_path": str(path),
      "context_length": context_length,
      "history_columns": history_columns,
    },
  )
  assert isinstance(margin, OneStepMargin)
  return margin


def _series(n: int) -> tuple[torch.Tensor, torch.Tensor]:
  gen = torch.Generator().manual_seed(4)
  known = torch.randn(n, generator=gen, dtype=torch.float64)
  noise = torch.randn(n, generator=gen, dtype=torch.float64)
  y = torch.empty(n, dtype=torch.float64)
  y[0] = noise[0]
  for t in range(1, n):
    y[t] = PHI * y[t - 1] + BETA * known[t] + noise[t]
  past = torch.randn(n, generator=gen, dtype=torch.float64)
  return y, torch.stack((known, past), dim=1)


def test_native_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """The 21 levels must come from config.json and be read where they sit.

  Reading them must not load the weights, and a 0.95 quantile must be the
  model's own 0.95 knot rather than a relabeled default-grid level.
  """
  with _fake_timestral(monkeypatch, tmp_path):
    y, x = _series(20)
    margin = _margin(tmp_path).fit(y, x=x)
    levels = margin._native_levels(y)
    torch.testing.assert_close(
      levels, torch.tensor(LEVELS, dtype=torch.float64)
    )
    assert FakeForecaster.loads == []
    query = torch.tensor([[0.3, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    mean = PHI * y[-1] + BETA * query[:, 0]
    upper = margin.icdf(torch.full((2,), 0.95), x=query)
    torch.testing.assert_close(upper, mean + 1.6448536269514722)
    other = _margin(tmp_path, batch_size=3).fit(y, x=x)
    other.icdf(torch.full((2,), 0.5), x=query)
    assert FakeForecaster.loads == [str(tmp_path)]


def test_prequential_pits(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Each fitted row's PIT must be its one-step closed form from its past."""
  with _fake_timestral(monkeypatch, tmp_path):
    y, x = _series(60)
    y[30] = math.nan
    x[30] = math.nan
    pits = _margin(tmp_path).fit(y, x=x).fitted_cdf()
    assert sorted(pits.isnan().nonzero().flatten().tolist()) == [0, 1, 30]
    rows = torch.tensor([s for s in range(2, 60) if s not in (30, 31)])
    exact = torch.special.ndtr(y[rows] - PHI * y[rows - 1] - BETA * x[rows, 0])
    inside = (exact > 0.01) & (exact < 0.99)
    torch.testing.assert_close(pits[rows][inside], exact[inside])


@pytest.mark.parametrize("history_columns", [0, 1])
def test_history_columns_are_past_covariates(
  history_columns: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Past-only columns must reach ``past_covariates`` over the window alone.

  The other columns are known covariates and must reach ``known_covariates``
  over the window and the forecast step, which is the query's value.
  """
  with _fake_timestral(monkeypatch, tmp_path):
    y, x = _series(12)
    margin = _margin(tmp_path, history_columns=history_columns).fit(y, x=x)
    query = torch.tensor([[0.7, 0.0]], dtype=torch.float64)
    margin.cdf(torch.zeros(1), x=query)
    call = FakeForecaster.calls[-1]
    past, known = call["past"], call["known"]
    assert isinstance(known, torch.Tensor)
    window = x[-8:].float().T
    if history_columns:
      assert isinstance(past, torch.Tensor)
      torch.testing.assert_close(past[0], window[1:])
      torch.testing.assert_close(known[0, :, :-1], window[:1])
    else:
      assert past is None
      torch.testing.assert_close(known[0, :, :-1], window)
    torch.testing.assert_close(
      known[0, :, -1], query[0, : known.shape[1]].float()
    )


def test_context_above_model_maximum(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A window longer than the checkpoint's maximum must be refused, not cut."""
  with _fake_timestral(monkeypatch, tmp_path, maximum=16):
    y, x = _series(40)
    margin = _margin(tmp_path, context_length=32).fit(y, x=x)
    query = torch.tensor([[0.7, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="at most 16 history rows; got 32"):
      margin.cdf(torch.zeros(1), x=query)
    with pytest.raises(ValueError, match="at most 16 history rows; got 17"):
      margin.fitted_cdf()
    pits = _margin(tmp_path, context_length=16).fit(y, x=x).fitted_cdf()
    assert int(pits.isnan().sum()) == 2
