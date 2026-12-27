"""Tests for the Torch-native Rosenblatt pair-copula estimator."""

from __future__ import annotations

from typing import cast

import numpy
import pytest
import torch
from pyvinecopulib.core import BicopBase, BicopLike

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  RosenblattBicop,
  TabPFNQuantileBackend,
)
from npcc.core import registry
from npcc.core.bicop import _sinkhorn_project
from npcc.core.margin import MarginOptions
from tests.conftest import normal_density_y


def random_uv(n: int = 30, *, seed: int = 0) -> torch.Tensor:
  generator = torch.Generator(device="cpu").manual_seed(seed)
  return 0.15 + 0.7 * torch.rand(
    (n, 2),
    generator=generator,
    dtype=torch.float64,
  )


def make_controls(
  *,
  transform: str = "logit",
  batch_size: int | None = None,
  sinkhorn_iters: int | None = None,
  cdf_n_int: int = 12,
) -> FitControlsRosenblattBicop:
  return FitControlsRosenblattBicop(
    backend="tabpfn-quantiles",
    transform=transform,  # ty: ignore[invalid-argument-type]
    device="cpu",
    batch_size=batch_size,
    sinkhorn_iters=sinkhorn_iters,
    projection_grid_size=21,
    cdf_n_int=cdf_n_int,
  )


def fit_bicop(
  patch_tabpfn: None,
  *,
  x: torch.Tensor | None = None,
  transform: str = "logit",
  sinkhorn_iters: int | None = None,
  cdf_n_int: int = 12,
) -> RosenblattBicop:
  del patch_tabpfn
  model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))
  return model.fit(
    random_uv(),
    make_controls(
      transform=transform,
      sinkhorn_iters=sinkhorn_iters,
      cdf_n_int=cdf_n_int,
    ),
    x=x,
  )


class TestRosenblattBicopConstruction:
  def test_implements_bicop_contract(self) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    assert isinstance(model, BicopBase)
    assert isinstance(model, BicopLike)

  def test_default_backend_is_tabpfn_quantiles(self) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    assert model.backend == "tabpfn-quantiles"
    assert model.transform == "logit"
    assert isinstance(model.v_given_ux_, TabPFNQuantileBackend)
    assert isinstance(model.u_given_vx_, TabPFNQuantileBackend)

  def test_fit_controls_replace_backend_configuration(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))
    controls = make_controls(
      transform="identity",
      batch_size=17,
    )

    model.fit(random_uv(), controls)

    assert model.backend == "tabpfn-quantiles"
    assert model.transform == "identity"
    assert model.batch_size == 17
    assert isinstance(model.v_given_ux_, TabPFNQuantileBackend)
    assert isinstance(model.u_given_vx_, TabPFNQuantileBackend)

  def test_default_batch_size_on_cpu_is_400(self) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    assert model.batch_size == 400
    assert model.v_given_ux_.batch_size == 400

  def test_controls_reach_both_inner_margins(
    self, register_hermetic_backends: None
  ) -> None:
    """Every setting a margin reads arrives on both directions' margins.

    ``from_data`` is how a vine builds each edge, so a setting dropped between
    the pair and its margins would hold on the pair and not where it acts.
    """
    del register_hermetic_backends
    controls = FitControlsRosenblattBicop(
      backend="normal-quantile", eps=2e-5, device="cpu", batch_size=17
    )

    pair = RosenblattBicop.from_data(random_uv(), controls)

    for margin in (pair.v_given_ux_, pair.u_given_vx_):
      assert margin.is_fitted
      assert margin.eps == 2e-5
      assert margin.batch_size == 17
      assert margin._device == torch.device("cpu")

  def test_fit_with_controls_replaces_the_margins(
    self, register_hermetic_backends: None
  ) -> None:
    """New controls build new margins rather than refitting the old ones.

    A margin keeps the settings it was built with, so refitting the old one
    under new controls would silently keep the old backend.
    """
    del register_hermetic_backends
    controls = FitControlsRosenblattBicop(
      backend="normal-quantile", device="cpu"
    )
    pair = RosenblattBicop(controls)
    old = (pair.v_given_ux_, pair.u_given_vx_)

    assert pair.fit(random_uv(), controls) is pair
    assert pair.v_given_ux_ is not old[0]
    assert pair.u_given_vx_ is not old[1]

  def test_fit_without_controls_keeps_the_margins(
    self, register_hermetic_backends: None
  ) -> None:
    """Omitting controls keeps the configuration the pair was built with."""
    del register_hermetic_backends
    pair = RosenblattBicop(
      FitControlsRosenblattBicop(
        backend="normal-quantile", device="cpu", batch_size=23
      )
    )
    old = (pair.v_given_ux_, pair.u_given_vx_)

    pair.fit(random_uv())

    assert pair.batch_size == 23
    assert (pair.v_given_ux_, pair.u_given_vx_) == old


class TestRosenblattBicopValidation:
  @pytest.mark.parametrize(
    "uv",
    [
      torch.tensor([0.2, 0.3], dtype=torch.float64),
      torch.ones((2, 1), dtype=torch.float64),
      torch.ones((2, 3), dtype=torch.float64),
    ],
  )
  def test_fit_rejects_invalid_shape(
    self,
    patch_tabpfn: None,
    uv: torch.Tensor,
  ) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
      model.fit(uv, make_controls())

  def test_fit_rejects_covariate_length_mismatch(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(ValueError, match="one row per observation"):
      model.fit(
        random_uv(10),
        make_controls(),
        x=torch.zeros((5, 2), dtype=torch.float64),
      )

  def test_pdf_rejects_covariate_length_mismatch(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)

    with pytest.raises(ValueError, match="one row per observation"):
      model.pdf(
        random_uv(10),
        x=torch.zeros((5, 2), dtype=torch.float64),
      )

  def test_fit_rejects_boundary_values(
    self,
    patch_tabpfn: None,
  ) -> None:
    uv = torch.tensor(
      [[0.5, 0.3], [0.0, 0.4]],
      dtype=torch.float64,
    )
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(ValueError, match="strictly inside"):
      model.fit(uv, make_controls())


def test_sinkhorn_project_rejects_nonpositive_iterations() -> None:
  density = torch.ones((3, 3), dtype=torch.float64)
  weights = torch.ones(3, dtype=torch.float64)

  with pytest.raises(ValueError, match="n_iters must be positive"):
    _sinkhorn_project(density, weights, weights, 0)


@pytest.mark.parametrize(
  "grid",
  [
    torch.tensor([0.25], dtype=torch.float64),
    (torch.arange(7, dtype=torch.float64) + 0.5) / 7,
    torch.tensor([0.1, 0.15, 0.6, 0.95], dtype=torch.float64),
  ],
)
def test_cell_weights_cover_the_unit_interval(grid: torch.Tensor) -> None:
  """The projection integrates over ``(0, 1)``, not over the grid's span.

  Trapezoidal weights stop at the outermost nodes, so a grid that does not
  reach the boundary would leave its end cells out of every margin. On a
  midpoint grid each node is its own cell, of width ``1 / m``.
  """
  weights = RosenblattBicop._cell_weights(grid)

  assert float(weights.sum()) == pytest.approx(1.0)
  assert bool((weights > 0).all())
  if grid.shape[0] == 7:
    torch.testing.assert_close(weights, torch.full_like(grid, 1 / 7))


class _FlatDiagonalBackend(ConditionalMargin):
  """Strong dependence, extrapolated flat beyond the data like a tree.

  ``V | U = u`` is logit-normal around ``logit(u)``, but ``u`` is clamped to
  ``[0.01, 0.99]`` first, as a fitted tree's prediction freezes past its last
  split. The density on a row at ``u`` near 0 then sits in the far tail.
  """

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    return None

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    center = torch.logit(x[:, :1].clamp(0.01, 0.99))
    scores = cast("torch.Tensor", torch.special.ndtri(alphas))
    return center + 0.5 * scores.unsqueeze(0)


def test_projection_keeps_the_mass_of_a_flat_extrapolating_backend() -> None:
  """The projection must not inflate a density it is meant to normalize.

  It was laid on ``[eps, 1 - eps]``, so its outer rows sat at the boundary,
  where a fitted backend extrapolates flat and its density is orders of
  magnitude off. Those rows were scaled up as much, and the interpolated
  scalings carried that to every query near the edge: the projected density
  integrated to about 3.6 here.
  """
  margin_keys = MarginOptions.__annotations__
  registry.register_backend(
    "flat-diagonal",
    lambda **kw: _FlatDiagonalBackend(
      **cast("MarginOptions", {k: v for k, v in kw.items() if k in margin_keys})
    ),
  )
  try:
    model = RosenblattBicop(
      FitControlsRosenblattBicop(
        backend="flat-diagonal", device="cpu", projection_grid_size=30
      )
    )
    model.fit(random_uv(50))
  finally:
    registry._REGISTRY.pop("flat-diagonal", None)
  axis = (torch.arange(20, dtype=torch.float64) + 0.5) / 20

  out = model.pdf_by_projection(
    torch.cartesian_prod(axis, axis), sinkhorn_iters=[None, 20]
  )

  raw, projected = (out[k].reshape(20, 20) for k in (None, 20))
  assert float(projected.mean()) == pytest.approx(1.0, abs=0.05)
  row_error = (projected.mean(dim=1) - 1.0).abs().max()
  assert row_error < (raw.mean(dim=1) - 1.0).abs().max()


class TestRosenblattBicopEvaluation:
  def test_pdf_is_the_exact_symmetric_average(
    self, register_hermetic_backends: None
  ) -> None:
    """The pair density is the average of its two directions, exactly.

    Each direction of the hermetic pair is the logit-normal, so the average is
    too; a weighting or Jacobian slip anywhere in the pair shows here as a
    number rather than as a shape.
    """
    del register_hermetic_backends
    pair = RosenblattBicop.from_data(
      random_uv(),
      FitControlsRosenblattBicop(backend="normal-quantile", device="cpu"),
    )
    y = torch.tensor([0.3, 0.5, 0.7], dtype=torch.float64)

    torch.testing.assert_close(
      pair.pdf(torch.column_stack((y, y))), normal_density_y(y)
    )

  def test_pdf_returns_positive_tensor(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(12, seed=1)

    result = model.pdf(uv)

    assert result.shape == (12,)
    assert result.dtype == torch.float64
    assert result.device.type == "cpu"
    assert torch.isfinite(result).all()
    assert torch.all(result > 0.0)

  def test_pdf_accepts_covariates(
    self,
    patch_tabpfn: None,
  ) -> None:
    train_x = torch.zeros((30, 2), dtype=torch.float64)
    model = fit_bicop(patch_tabpfn, x=train_x)

    result = model.pdf(
      random_uv(8, seed=2),
      x=torch.zeros((8, 2), dtype=torch.float64),
    )

    assert result.shape == (8,)

  def test_log_pdf_matches_pdf(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(8, seed=3)

    torch.testing.assert_close(model.log_pdf(uv), torch.log(model.pdf(uv)))

  def test_loglik_matches_summed_log_pdf(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(8, seed=4)

    torch.testing.assert_close(model.loglik(uv), model.log_pdf(uv).sum())

  def test_pdf_grid_matches_pointwise_pdf(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    u_grid = torch.linspace(0.25, 0.75, 4, dtype=torch.float64)
    v_grid = torch.linspace(0.3, 0.7, 5, dtype=torch.float64)

    result = model.pdf_grid(u_grid, v_grid)
    uv = torch.column_stack(
      (
        u_grid.repeat_interleave(len(v_grid)),
        v_grid.repeat(len(u_grid)),
      )
    )
    expected = model.pdf(uv).reshape(len(u_grid), len(v_grid))

    assert result.shape == (4, 5)
    torch.testing.assert_close(result, expected)

  def test_pdf_grid_rejects_multiple_covariate_rows(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    grid = torch.linspace(0.2, 0.8, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match=r"shape \(p,\) or \(1, p\)"):
      model.pdf_grid(
        grid,
        grid,
        x_row=torch.zeros((2, 1), dtype=torch.float64),
      )

  def test_hfuncs_return_probabilities(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(10, seed=5)

    first = model.hfunc1(uv)
    second = model.hfunc2(uv)

    assert first.shape == (10,)
    assert second.shape == (10,)
    assert torch.all((first > 0.0) & (first < 1.0))
    assert torch.all((second > 0.0) & (second < 1.0))

  def test_inverse_hfuncs_invert_forward_hfuncs(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(10, seed=6)

    first_input = torch.column_stack((uv[:, 0], model.hfunc1(uv)))
    second_input = torch.column_stack((model.hfunc2(uv), uv[:, 1]))

    torch.testing.assert_close(
      model.hinv1(first_input),
      uv[:, 1],
      atol=2e-2,
      rtol=2e-2,
    )
    torch.testing.assert_close(
      model.hinv2(second_input),
      uv[:, 0],
      atol=2e-2,
      rtol=2e-2,
    )

  def test_cdf_returns_probabilities(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn, cdf_n_int=16)

    result = model.cdf(random_uv(6, seed=7))

    assert result.shape == (6,)
    assert torch.all((result >= 0.0) & (result <= 1.0))

  def test_cdf_grid_matches_pointwise_cdf(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn, cdf_n_int=32)
    grid = torch.linspace(0.25, 0.75, 4, dtype=torch.float64)

    result = model.cdf_grid(grid, grid, n_int=32)
    uv = torch.column_stack(
      (
        grid.repeat_interleave(len(grid)),
        grid.repeat(len(grid)),
      )
    )
    expected = model.cdf(uv).reshape(len(grid), len(grid))

    torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)


class TestRosenblattBicopSampling:
  def test_sample_is_seeded(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)

    first = model.sample(10, seeds=[42])
    second = model.sample(10, seeds=[42])

    assert first.shape == (10, 2)
    assert first.dtype == torch.float64
    assert first.device.type == "cpu"
    torch.testing.assert_close(first, second)

  def test_qrng_sample_is_seeded(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)

    first = model.sample(10, qrng=True, seeds=[42])
    second = model.sample(10, qrng=True, seeds=[42])

    torch.testing.assert_close(first, second)

  def test_sample_accepts_covariates(
    self,
    patch_tabpfn: None,
  ) -> None:
    train_x = torch.zeros((30, 2), dtype=torch.float64)
    model = fit_bicop(patch_tabpfn, x=train_x)

    result = model.sample(
      8,
      x=torch.zeros((8, 2), dtype=torch.float64),
      seeds=[42],
    )

    assert result.shape == (8, 2)

  def test_flip_swaps_the_two_arguments(
    self,
    patch_tabpfn: None,
  ) -> None:
    """The flipped pair must be this pair with its arguments exchanged.

    A vine relabeled to draw along another order moves a pair onto a slot
    whose arguments come the other way round, through ``flip``. A flip that
    kept a regression in its old direction would evaluate the slot's
    density, h-functions or inverses off the wrong conditional law, and one
    that refitted or copied the regressions would no longer be the fitted
    pair. The original pair must be left as it was.
    """
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(10, seed=12)
    vu = uv.flip(1)
    before = model.pdf(uv)

    flipped = model.flip()

    assert flipped.v_given_ux_ is model.u_given_vx_
    assert flipped.u_given_vx_ is model.v_given_ux_
    torch.testing.assert_close(flipped.pdf(vu), before)
    torch.testing.assert_close(flipped.hfunc1(vu), model.hfunc2(uv))
    torch.testing.assert_close(flipped.hfunc2(vu), model.hfunc1(uv))
    torch.testing.assert_close(flipped.hinv1(vu), model.hinv2(uv))
    torch.testing.assert_close(flipped.hinv2(vu), model.hinv1(uv))
    assert torch.equal(model.pdf(uv), before)


class TestRosenblattBicopTau:
  def test_tau_is_deterministic_and_bounded(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)

    first = model.tau(n=100, seeds=[42])
    second = model.tau(n=100, seeds=[42])

    assert -1.0 <= first <= 1.0
    assert first == pytest.approx(second)

  def test_tau_rejects_small_sample(self, patch_tabpfn: None) -> None:
    model = fit_bicop(patch_tabpfn)

    with pytest.raises(ValueError, match="at least 10"):
      model.tau(n=9)

  def test_tau_rejects_multiple_covariate_rows(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn)

    with pytest.raises(ValueError, match=r"shape \(p,\) or \(1, p\)"):
      model.tau(torch.zeros((2, 1), dtype=torch.float64))


class TestSinkhornProjection:
  def test_projection_preserves_shape_and_nonnegativity(
    self,
    patch_tabpfn: None,
  ) -> None:
    model = fit_bicop(patch_tabpfn, sinkhorn_iters=3)
    uv = random_uv(10, seed=8)

    result = model.pdf(uv)

    assert result.shape == (10,)
    assert torch.all(result >= 0.0)

  def test_projection_grid_pdf_is_finite(self, patch_tabpfn: None) -> None:
    model = fit_bicop(patch_tabpfn, sinkhorn_iters=3)
    grid = torch.linspace(0.2, 0.8, 8, dtype=torch.float64)

    result = model.pdf_grid(grid, grid)

    assert result.shape == (8, 8)
    assert torch.isfinite(result).all()
    assert torch.all(result >= 0.0)


class TestProjectionSweep:
  """Evaluating one fit under several Sinkhorn counts."""

  def test_matches_setting_the_control_and_calling_pdf(
    self,
    patch_tabpfn: None,
  ) -> None:
    """The fast path must answer exactly what the slow one did.

    `pdf_by_projection` exists to avoid re-paying for the inner-backend
    passes, not to approximate them. If it ever diverged from setting
    `sinkhorn_iters` and calling `pdf`, the study's numbers would change on a
    performance fix.
    """
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(8, seed=5)

    fast = model.pdf_by_projection(uv, sinkhorn_iters=[None, 2, 5])

    for iters in (None, 2, 5):
      model.sinkhorn_iters = iters
      torch.testing.assert_close(fast[iters], model.pdf(uv))

  def test_pays_for_the_backend_passes_once(
    self,
    patch_tabpfn: None,
  ) -> None:
    """Sweeping by hand re-ran every inner-backend pass per iteration count.

    Both evaluations a projection needs -- the density at the points and the
    density on the projection grid per unique covariate row -- are the same
    whatever the iteration count, so a sweep that called `pdf` per value paid
    for them again each time. That is the whole cost; the Sinkhorn iteration
    reaches no backend.
    """
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(8, seed=5)
    calls = 0
    inner = model.v_given_ux_.pdf_grid

    def counted(
      y_grid: torch.Tensor,
      /,
      *,
      x: torch.Tensor,
      batch_size: int | None = None,
    ) -> torch.Tensor:
      nonlocal calls
      calls += 1
      return inner(y_grid, x=x, batch_size=batch_size)

    model.v_given_ux_.pdf_grid = counted  # ty: ignore[invalid-assignment]
    model.pdf_by_projection(uv, sinkhorn_iters=[2, 5, 9])
    swept = calls

    calls = 0
    for iters in (2, 5, 9):
      model.sinkhorn_iters = iters
      model.pdf(uv)

    assert swept > 0, "nothing was counted; the probe missed its target"
    assert swept * 3 == calls, (swept, calls)

  def test_an_unprojected_entry_needs_no_grid_at_all(
    self,
    patch_tabpfn: None,
  ) -> None:
    """`normalize = ["none"]` is the configured default and must stay free.

    The projection grid is evaluated only once some count projects, so asking
    only for `None` must not reach the backends' grid evaluation at all --
    otherwise sharing it across a sweep would have made the common
    single-entry case slower than it was.
    """
    model = fit_bicop(patch_tabpfn)
    calls = 0
    inner = model.v_given_ux_.pdf_grid

    def counted(
      y_grid: torch.Tensor,
      /,
      *,
      x: torch.Tensor,
      batch_size: int | None = None,
    ) -> torch.Tensor:
      nonlocal calls
      calls += 1
      return inner(y_grid, x=x, batch_size=batch_size)

    model.v_given_ux_.pdf_grid = counted  # ty: ignore[invalid-assignment]
    model.pdf_by_projection(random_uv(8, seed=5), sinkhorn_iters=[None])

    assert calls == 0


class TestPlacement:
  """Inputs are brought onto the estimator's dtype and device.

  ``PlacementMixin._prep`` infers a placement from arrays the object holds,
  and finds none on these estimators -- so it returned its argument untouched,
  and the half-placement written in its stead placed the copula arguments and
  left the covariates alone. On CUDA that met a host ``x`` with a device ``u``
  inside a ``column_stack``; on every device it let a float32 input stay
  float32 under a float64 contract.
  """

  def test_prep_normalizes_dtype_and_device(self, patch_tabpfn: None) -> None:
    model = fit_bicop(patch_tabpfn)

    placed = model._prep(numpy.asarray([[0.3, 0.4]], dtype=numpy.float32))

    assert placed.dtype is torch.float64
    assert placed.device == model._device

  @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
  def test_pdf_returns_float64_whatever_it_is_given(
    self, patch_tabpfn: None, dtype: torch.dtype
  ) -> None:
    model = fit_bicop(patch_tabpfn)
    uv = torch.tensor([[0.3, 0.4], [0.6, 0.7]], dtype=dtype)

    assert model.pdf(uv).dtype is torch.float64

  def test_covariates_are_placed_alongside_the_observations(
    self, patch_tabpfn: None
  ) -> None:
    """A float32 covariate matrix must not poison the feature matrix.

    `u` and `x` are concatenated, so placing only one of them is what a
    device mismatch -- and, on one device, a silent downcast -- comes from.
    """
    x = torch.zeros((30, 2), dtype=torch.float64)
    model = fit_bicop(patch_tabpfn, x=x)

    out = model.pdf(
      torch.tensor([[0.3, 0.4]], dtype=torch.float32),
      x=torch.zeros((1, 2), dtype=torch.float32),
    )

    assert out.dtype is torch.float64

  def test_the_inherited_plot_runs(self, patch_tabpfn: None) -> None:
    """``BicopBase.plot`` manufactures a NumPy grid and places it via ``_prep``.

    The one path that reaches these estimators with a foreign array type, and
    the reason ``_prep`` returning its argument untouched was survivable
    before: the density evaluation re-placed it. Nothing re-places the grid.
    """
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    model = fit_bicop(patch_tabpfn)
    model.plot(grid_size=8)

    matplotlib.pyplot.close("all")

  def test_cdf_grid_accumulates_in_float64(self, patch_tabpfn: None) -> None:
    """The cumulative integral used to land in a dtype-less ``torch.zeros``."""
    model = fit_bicop(patch_tabpfn)
    grid = torch.linspace(0.1, 0.9, 5, dtype=torch.float64)

    assert model.cdf_grid(grid, grid, n_int=8).dtype is torch.float64


class TestControlsContract:
  def test_tau_accepts_a_one_dimensional_covariate_row(
    self, patch_tabpfn: None
  ) -> None:
    """``(p,)`` is documented, and was rejected.

    The reshape tested ``x_row.dim == 1``, comparing a bound method to an
    int, so a 1-D row was never reshaped and then tripped the shape check.
    """
    x = torch.zeros((30, 1), dtype=torch.float64)
    model = fit_bicop(patch_tabpfn, x=x)

    flat = model.tau(torch.zeros(1, dtype=torch.float64), n=50)
    column = model.tau(torch.zeros((1, 1), dtype=torch.float64), n=50)

    assert flat == pytest.approx(column)

  def test_an_array_in_the_controls_slot_names_the_argument_order(
    self, patch_tabpfn: None
  ) -> None:
    """``fit(uv, x)`` binds covariates to ``controls``; say so."""
    del patch_tabpfn
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(TypeError, match="array where `controls` goes"):
      model.fit(
        random_uv(),
        # A tensor where controls go, on purpose: the guard under test.
        torch.zeros((30, 2), dtype=torch.float64),  # ty: ignore[invalid-argument-type]
      )

  def test_a_setting_that_cannot_be_honored_is_refused(self) -> None:
    """``ControlsLike`` asks a consumer to refuse, not to drop silently."""

    class ForeignControls:
      def to_dict(self) -> dict[str, object]:
        return {"backend": "tabpfn-quantiles", "tree_criterion": "tau"}

    with pytest.raises(ValueError, match="cannot honor tree_criterion"):
      RosenblattBicop(ForeignControls())

  def test_a_foreign_controls_object_carrying_only_known_settings_works(
    self,
  ) -> None:
    class ForeignControls:
      def to_dict(self) -> dict[str, object]:
        return {"backend": "tabpfn-quantiles", "device": "cpu", "eps": 1e-5}

    model = RosenblattBicop(ForeignControls())

    assert model.eps == pytest.approx(1e-5)
    assert model._device == torch.device("cpu")

  def test_vine_controls_are_valid_pair_controls(self) -> None:
    model = RosenblattBicop(
      FitControlsRosenblattVinecop(device="cpu", eps=1e-4)
    )

    assert model.eps == pytest.approx(1e-4)


class TestTheBicopBaseContract:
  """The leaves this estimator writes, and the dispatchers it does not."""

  def test_every_public_evaluation_member_comes_from_the_base(self) -> None:
    """A leftover override would bypass the base's var_types dispatch.

    The migration's whole premise is that this class writes continuous leaves
    and overrides no public member. An override that survived would still
    work today -- the pair is continuous -- and would silently skip the
    dispatch the moment anything declared a type.
    """
    for name in ("pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2"):
      assert getattr(RosenblattBicop, name) is getattr(BicopBase, name), name

  def test_the_pair_declares_that_it_reads_covariates(self) -> None:
    """`pair_eval` reads `supports_covariates` before it calls the leaf.

    `BicopBase` defaults the flag to `False`, and this pair is conditional by
    construction. Without the declaration every covariate evaluation raises a
    `TypeError` naming the class instead of reaching leaves that all declare
    `x` -- the leaf signature was never what marked a pair conditional.
    """
    assert RosenblattBicop.supports_covariates is True

  @pytest.mark.parametrize("var_types", [["d", "c"], ["c", "d"], ["d", "d"]])
  def test_fit_refuses_a_discrete_declaration(
    self,
    patch_tabpfn: None,
    var_types: list[str],
  ) -> None:
    """`fit` used to `del var_types`, accepting an atom it cannot model.

    The vine's engines declare an edge's types on the pair only *after* it is
    fitted, so `fit` is the first place an atom is visible. Dropping it there
    meant a discrete edge was accepted and then answered with a difference
    quotient of a trapezoidal integration -- a plausible number from a model
    that estimates no atom.
    """
    del patch_tabpfn
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(ValueError, match="must model continuous pairs"):
      model.fit(random_uv(), make_controls(), var_types=var_types)

  def test_with_var_types_refuses_a_discrete_declaration(self) -> None:
    """`with_var_types` is the other door, and the one the engines use.

    Refusing only in `fit` would leave a pre-fitted pair declarable through
    `_declared`, which the fit engines call on every edge carrying an atom.
    """
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    with pytest.raises(ValueError, match="must model continuous pairs"):
      model.with_var_types(["d", "c"])

  def test_declaring_a_pair_continuous_returns_it_unchanged(self) -> None:
    """A refusal that did not test for "d" would break the cascade.

    `continuous_of` calls `with_var_types()` with the all-continuous default
    on every pair in the inverse-Rosenblatt cascade and in the density plot,
    so an unconditional raise would make both unreachable.
    """
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))

    assert model.with_var_types() is model
    assert model.with_var_types(["c", "c"]) is model

  def test_the_domain_clamp_is_eps_and_not_the_library_width(self) -> None:
    """Inheriting `_prep_args` would clamp at ~1e-10 instead of at `eps`.

    Asserted on the hook rather than through a density, because a density
    would only notice where it varies: the inherited clamp does not raise and
    does not change a shape, it moves the value the inner regressors see. They
    are fitted on `logit(u)`, where the two widths are some ten units of
    feature space apart, so the defect this prevents is silent by
    construction.
    """
    model = RosenblattBicop(FitControlsRosenblattBicop(device="cpu", eps=1e-3))

    prepped = model._prep_args(
      torch.tensor([[1e-6, 1.0 - 1e-6]], dtype=torch.float64)
    )

    torch.testing.assert_close(
      prepped, torch.tensor([[1e-3, 1.0 - 1e-3]], dtype=torch.float64)
    )

  @pytest.mark.parametrize(
    "name", ["pdf", "cdf", "hfunc1", "hfunc2", "hinv1", "hinv2", "loglik"]
  )
  def test_boundary_values_are_rejected_on_every_inherited_member(
    self,
    patch_tabpfn: None,
    name: str,
  ) -> None:
    """A rejection written inside a leaf could never fire.

    The base clamps in `_prep_args` before a leaf sees anything, so the check
    has to sit in that hook. Each public member reaches it through `_atoms`,
    and `loglik` reaches it one level further out through `pdf`.
    """
    model = fit_bicop(patch_tabpfn)

    with pytest.raises(ValueError, match="strictly inside"):
      getattr(model, name)(torch.tensor([[0.0, 0.5]], dtype=torch.float64))

  def test_hinv_reads_the_backend_quantile_rather_than_bisecting(
    self,
    patch_tabpfn: None,
  ) -> None:
    """`_hinv1_raw` is optional upstream, and the default is far worse.

    Without the override the base bisects `_hfunc1_raw` through
    `solve_increasing`, turning one inner `icdf` into tens of batched forward
    passes and returning an approximation of a quantile the backend knows
    exactly.
    """
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(5, seed=11)

    result = model.hinv1(uv)
    expected = model.v_given_ux_.icdf(
      uv[:, 1], x=model._features(uv[:, 0], model._default_x(5))
    )

    torch.testing.assert_close(result, expected)

  def test_the_projection_runs_when_the_base_dispatcher_calls(
    self,
    patch_tabpfn: None,
  ) -> None:
    """The Sinkhorn projection used to live in a public `pdf` override.

    Moved into `_pdf_raw`, it has to still run on every path that reaches the
    pair through the base -- `loglik`, `plot`, and each vine cascade -- which
    a projection left in an override would have skipped.
    """
    projected = fit_bicop(patch_tabpfn, sinkhorn_iters=3)
    plain = fit_bicop(patch_tabpfn)
    uv = random_uv(6, seed=3)

    assert not torch.allclose(projected.pdf(uv), plain.pdf(uv))
    assert projected.loglik(uv) != plain.loglik(uv)

  def test_the_projection_count_can_be_changed_after_the_fit(
    self,
    patch_tabpfn: None,
  ) -> None:
    """The study sweeps the projection over one fit and must not refit.

    `sinkhorn_iters` is a setting on the controls, so a sweep over it writes
    the setting between evaluations. That only works because nothing about the projection is
    fixed at fit time, and a sweep that silently returned the unprojected
    density would compare a setting against itself.
    """
    model = fit_bicop(patch_tabpfn)
    uv = random_uv(5, seed=13)

    unprojected = model.pdf(uv).clone()

    model.sinkhorn_iters = 3
    projected = model.pdf(uv)

    assert not torch.allclose(unprojected, projected)
