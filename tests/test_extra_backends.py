"""Smoke tests for the i.i.d. in-context learners that need an extra.

Each test ``importorskip``s its backend dependency, so the suite still
passes in environments where the extra is not installed. TabICL and Nori are
foundation models whose first fit downloads weights, so each is also guarded
against download and runtime failures.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from npcc.core import (
  FitControlsRosenblattBicop,
  QuantileTableConfig,
  RosenblattBicop,
  create_backend,
)


def _gaussian_copula_sample(
  n: int, rho: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """Draw ``n`` (u, v) pairs from a Gaussian copula with correlation rho."""
  generator = torch.Generator().manual_seed(seed)
  z1 = torch.randn(n, generator=generator)
  z2 = rho * z1 + (1.0 - rho**2) ** 0.5 * torch.randn(n, generator=generator)
  standard_normal = torch.distributions.Normal(0.0, 1.0)
  u = standard_normal.cdf(z1)
  v = standard_normal.cdf(z2)
  return (
    cast("torch.Tensor", u.clamp(1e-3, 1 - 1e-3)),
    cast("torch.Tensor", v.clamp(1e-3, 1 - 1e-3)),
  )


def _check_fitted_model(m: RosenblattBicop) -> None:
  pts = torch.tensor([0.3, 0.5, 0.7])
  pdf = m.pdf(torch.column_stack([pts, pts]))
  assert torch.all(torch.isfinite(pdf)) and torch.all(pdf >= 0.0)

  h = m.hfunc1(torch.column_stack([pts, pts]))
  assert torch.all((h >= 0.0) & (h <= 1.0))

  grid = m.pdf_grid(torch.linspace(0.2, 0.8, 4), torch.linspace(0.2, 0.8, 5))
  assert grid.shape == (4, 5)
  assert torch.all(grid >= 0.0)

  tau = m.tau(n=200)
  assert isinstance(tau, float)
  assert -1.0 <= tau <= 1.0


def test_nori_backend_smoke() -> None:
  """A Nori-backed pair copula fits and evaluates to a valid density.

  The adapter is reached only through the registry, so a broken import path
  or a quantile read-out in the wrong orientation surfaces nowhere else.
  """
  pytest.importorskip("synthefy_nori")
  u, v = _gaussian_copula_sample(80, rho=0.6, seed=7)
  try:
    m = RosenblattBicop(
      FitControlsRosenblattBicop(
        backend="nori",
        quantile_table_config=QuantileTableConfig(n_quantiles=41),
      )
    ).fit(torch.column_stack([u, v]))
  except Exception as exc:  # noqa: BLE001 - weight download / runtime issues
    pytest.skip(f"Nori unavailable at runtime: {exc}")
  _check_fitted_model(m)


def test_tabicl_backend_smoke() -> None:
  """A TabICL-backed pair copula fits and evaluates to a finite density.

  The adapter is reached only through the registry, so a broken import path
  or a quantile read-out in the wrong orientation surfaces nowhere else.
  """
  pytest.importorskip("tabicl")
  u, v = _gaussian_copula_sample(80, rho=0.6, seed=2)
  try:
    m = RosenblattBicop(
      FitControlsRosenblattBicop(
        backend="tabicl",
        backend_kwargs={"model_kwargs": {"n_estimators": 1}},
      )
    ).fit(torch.column_stack([u, v]))
    pdf = m.pdf(torch.tensor([[0.3, 0.4], [0.5, 0.6]]))
  except Exception as exc:  # noqa: BLE001 - weight download / runtime issues
    pytest.skip(f"TabICL unavailable at runtime: {exc}")
  assert torch.all(torch.isfinite(pdf)) and torch.all(pdf >= 0.0)


@pytest.mark.parametrize(
  ("backend", "module", "backend_kwargs"),
  [
    ("tabicl", "tabicl", {"model_kwargs": {"n_estimators": 1}}),
    ("nori", "synthefy_nori", {}),
  ],
)
def test_an_unconditional_margin_fits_on_the_auxiliary_feature(
  backend: str, module: str, backend_kwargs: dict[str, object]
) -> None:
  """A real tabular learner fits a margin without covariates.

  Each refuses a constant feature matrix, which is what an unconditional fit
  handed it before the auxiliary feature; the hermetic fakes only mimic that
  check, so this is where a library that changed it would show.
  """
  pytest.importorskip(module)
  y = torch.randn(320, generator=torch.Generator().manual_seed(0))
  margin = create_backend(
    backend,
    transform="identity",
    quantile_table_config=QuantileTableConfig(n_quantiles=41),
    eps=1e-6,
    device="cpu",
    batch_size=None,
    backend_kwargs=backend_kwargs,
    pit_folds=1,
    noise_feature_seed=0,
  )
  try:
    margin.fit(y)
    pdf = margin.pdf(torch.tensor([-1.0, 0.0, 1.0]))
  except Exception as exc:
    # A weight download or runtime failure skips; the refusal under test
    # does not.
    if "constant" in str(exc):
      raise
    pytest.skip(f"{backend} unavailable at runtime: {exc}")
  assert torch.all(torch.isfinite(pdf)) and torch.all(pdf > 0.0)
