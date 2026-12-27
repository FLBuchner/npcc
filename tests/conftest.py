"""
Shared test fixtures and fakes for npcc tests.

Skips the entire suite when ``tabpfn`` cannot be imported (the package
is a hard runtime dependency, but importing it needs a working auth
setup, so the test layer absorbs its absence).

Every fake has one ground truth, ``Z ~ Normal(0, 1)`` on the modeled scale,
whose quantile function ``Q(alpha) = Phi^{-1}(alpha)`` is what it predicts. The
quantile table interpolates linearly in ``Phi^{-1}(alpha)``, so it reproduces
that distribution exactly, whatever its smoothing:

- :class:`FakeTabPFNRegressor` mimics ``TabPFNRegressor``'s
  ``output_type="quantiles"``, one array per level;
- :class:`NormalQuantileBackend` is a TabPFN-free backend registered as
  ``"normal-quantile"``, which proves the registry and the vine cascade
  without any third-party model.

Every fake that stands in for a tabular in-context learner refuses, as the
real ones do, to be fitted on features that are all constant
(:func:`refuse_constant_features`).

:class:`ARForecaster` is the chronological counterpart, a closed-form
Gaussian AR(1) one-step forecaster registered as ``"ar-forecaster"``.

A run that does not select the ``cuda`` tests sees no CUDA device
(:func:`pytest_configure`), so every other test runs on the CPU wherever it
runs.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from collections.abc import Iterator
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, ClassVar, Unpack, cast

import numpy as np
import pytest
import torch

# pytest's own `-m` parser: a run selects a test exactly when it does.
from _pytest.mark.expression import Expression

pytest.importorskip("tabpfn")

from npcc.core import ConditionalMargin, QuantileTableConfig, registry
from npcc.core.backends._history import OneStepMargin
from npcc.core.margin import MarginOptions

if TYPE_CHECKING:
  from pathlib import Path

#: The single symbol the TabPFN backends build their regressor through.
TABPFN_TARGET = "npcc.core.backends.tabpfn_quantile.TabPFNRegressor"

#: Mass beyond each end of the default quantile table.
TAIL_MASS = 0.5 * math.erfc(QuantileTableConfig().normal_limit / math.sqrt(2.0))


def selects_cuda(markexpr: str) -> bool:
  """Whether ``-m markexpr`` selects a test whose one mark is ``cuda``.

  An empty expression selects every test, that one included.
  """
  if not markexpr.strip():
    return True
  return Expression.compile(markexpr).evaluate(lambda name, **_: name == "cuda")


def pytest_configure(config: pytest.Config) -> None:
  """Hide every CUDA device from a run that does not select the ``cuda`` tests.

  No other test names a device, and ``resolve_device(None)`` picks ``cuda``
  wherever one exists, so each xdist worker of ``make test`` would otherwise
  open a CUDA context of its own and place its tensors on the GPU. That is
  not the CPU suite CI runs, and a GPU that cannot hold several contexts at
  once fails those tests at random. ``make test-cuda``'s ``-m cuda`` keeps
  the devices. Nothing imported above queries CUDA, so hiding it here, before
  collection, still takes effect.
  """
  if not selects_cuda(config.getoption("markexpr")):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def refuse_constant_features(X: np.ndarray | torch.Tensor) -> None:
  """Raise as TabPFN, TabICL and Nori do on features that are all constant.

  Each drops a feature constant across the fit rows and fails when none is
  left, so a fake that skipped the check would accept an unconditional fit
  no real backend can make.
  """
  X_t = torch.as_tensor(X)
  if X_t.shape[0] == 0 or bool((X_t == X_t[:1]).all()):
    raise ValueError("All features are constant and would have been removed!")


def normal_quantiles(levels: torch.Tensor) -> torch.Tensor:
  """``Phi^{-1}`` of ``levels``, the ground truth every fake predicts."""
  return cast("torch.Tensor", torch.special.ndtri(levels))


class FakeTabPFNRegressor:
  """Mimics ``TabPFNRegressor``'s quantile output for ``Z ~ Normal(0, 1)``.

  Like the real regressor, it returns one array of ``n_samples`` per level.
  Unlike it, it names no checkpoint unless given one, so the adapter has none
  to load.
  """

  def __init__(self, *, model_path: object = None, **_: object) -> None:
    self.fitted_: bool = False
    self.model_path = model_path

  @classmethod
  def create_default_for_version(
    cls, version: object, **overrides: object
  ) -> FakeTabPFNRegressor:
    return cls(**overrides)

  def fit(self, X: np.ndarray, y: np.ndarray) -> FakeTabPFNRegressor:
    refuse_constant_features(X)
    self.fitted_ = True
    return self

  def predict(
    self,
    X: np.ndarray,
    *,
    output_type: str = "mean",
    quantiles: list[float] | None = None,
  ) -> object:
    if output_type != "quantiles":
      raise ValueError(f"Unsupported output_type: {output_type}")
    if quantiles is None:
      raise ValueError("quantiles is required for output_type='quantiles'.")
    levels = normal_quantiles(torch.as_tensor(quantiles, dtype=torch.float64))
    return [np.full(X.shape[0], q) for q in levels.tolist()]


class BadShapeQuantileRegressor(FakeTabPFNRegressor):
  """Returns a 3-D quantile array to trigger the unexpected-shape error."""

  def predict(
    self,
    X: np.ndarray,
    *,
    output_type: str = "mean",
    quantiles: list[float] | None = None,
  ) -> object:
    del X, output_type, quantiles
    return np.zeros((2, 3, 4))


@pytest.fixture
def patch_tabpfn(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(TABPFN_TARGET, FakeTabPFNRegressor)


@pytest.fixture
def patch_bad_shape(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(TABPFN_TARGET, BadShapeQuantileRegressor)


def normal_density_y(y: torch.Tensor) -> torch.Tensor:
  """Analytic ``f_Y(y)`` under logit transform with Z ~ Normal(0, 1)."""
  z = torch.logit(y)
  return torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / (y * (1.0 - y))


class NormalQuantileBackend(ConditionalMargin):
  """Closed-form quantile backend for Z ~ Normal(0, 1); no external model."""

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    return None

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    row = normal_quantiles(alphas)
    return row.unsqueeze(0).expand(x.shape[0], -1).clone()


class LinearGaussianBackend(ConditionalMargin):
  """Gaussian linear regression of the modeled response on every feature.

  Unlike :class:`NormalQuantileBackend`, whose pair copulas are all the
  independence copula, its answers follow the data and the conditioning rows,
  so vines on different structures differ, and a value read from the wrong
  rows shows.
  """

  _beta: torch.Tensor
  _sd: torch.Tensor

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    design = torch.cat([torch.ones_like(z).unsqueeze(1), x], dim=1)
    # The minimum-norm solution, through the SVD. An unconditional fit's
    # design holds the zero column, so it is rank deficient, and lstsq's CPU
    # default `gelsy` reads a pivot array that torch through 2.11 leaves
    # uninitialized (pytorch#187436): now and then it pivots the zero column
    # first, ranks the design 0 and returns all-zero coefficients.
    beta = torch.linalg.pinv(design) @ z
    self._beta = beta
    self._sd = (z - design @ beta).std()

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
    mean = torch.cat([ones, x], dim=1) @ self._beta
    return mean.unsqueeze(1) + self._sd * normal_quantiles(alphas)


class FeatureHungryBackend(LinearGaussianBackend):
  """:class:`LinearGaussianBackend` behind a tabular learner's feature check.

  It declares :attr:`~npcc.core.ConditionalMargin.requires_features` and
  refuses constant features the way the real learners do. Its answers depend
  on the features it was fitted on, so an auxiliary feature drawn differently
  shows, and every fit's and prediction's features are kept, in call order,
  in :attr:`fitted_on` and :attr:`predicted_at`.
  """

  requires_features = True

  def __init__(self, **margin: Unpack[MarginOptions]) -> None:
    super().__init__(**margin)
    self.fitted_on: list[torch.Tensor] = []
    self.predicted_at: list[torch.Tensor] = []

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    refuse_constant_features(x)
    self.fitted_on.append(x.clone())
    super()._fit_model(x, z)

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    self.predicted_at.append(x.clone())
    return super()._predict_quantiles(x, alphas)


def normal_quantile_factory(**kwargs: object) -> NormalQuantileBackend:
  """A registry factory for :class:`NormalQuantileBackend`.

  It takes the construction arguments every factory is handed and ignores any
  backend-specific ones, so it stands in for a backend of any configuration.
  """
  margin = {
    k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
  }
  return NormalQuantileBackend(**cast("MarginOptions", margin))


class ARForecaster(OneStepMargin):
  """A one-step forecaster for ``z_t = phi z_{t-1} + beta x_t + sigma e_t``.

  It forecasts from the last observed response in the window, ``k`` steps
  back, as ``Normal(phi^k z + beta q, sigma^2 (1 - phi^(2k)) / (1 - phi^2))``
  with ``q`` the query's first feature, on TS-ICL's 99 native levels. The
  last observed slot is read across the whole batch, the way TS-ICL's
  ``nan_fill="batch"`` drops slots, so a batch mixing missing patterns would
  change its answers. Every call's window shape is kept in :attr:`calls`, and its windows and
  queries in :attr:`windows`.
  """

  phi = 0.6
  beta = 0.5
  sigma = 1.0

  def __init__(
    self,
    *,
    context_length: int,
    history_columns: int = 0,
    pending_rows: int = 0,
    min_history: int = 2,
    **margin: Unpack[MarginOptions],
  ) -> None:
    super().__init__(
      model_path=".",
      context_length=context_length,
      history_columns=history_columns,
      pending_rows=pending_rows,
      min_history=min_history,
      **margin,
    )
    self.calls: list[tuple[int, int]] = []
    self.windows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    self._check_grid()
    return torch.arange(1, 100, dtype=x.dtype, device=x.device) / 100

  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    self.calls.append((targets.shape[0], targets.shape[1]))
    self.windows.append((targets.clone(), features.clone(), queries.clone()))
    last = int(targets.isfinite().any(0).nonzero().max())
    lag = targets.shape[1] - last
    mean = self.phi**lag * targets[:, last].double() + self.beta * queries[:, 0]
    sd = self.sigma * math.sqrt((1 - self.phi ** (2 * lag)) / (1 - self.phi**2))
    q = mean[:, None] + sd * normal_quantiles(self._native_levels(queries))
    return self._quantile_rows(q, queries, levels_first=False)


@pytest.fixture
def register_ar_forecaster() -> Iterator[None]:
  """Register :class:`ARForecaster` as ``"ar-forecaster"``."""
  registry.register_backend(
    "ar-forecaster",
    ARForecaster,
    supports_missing_history=True,
    requires_chronological_history=True,
    default_batch_size=registry.ONE_STEP_BATCH_SIZE,
  )
  try:
    yield
  finally:
    registry._REGISTRY.pop("ar-forecaster", None)


#: The horizon :class:`FakeTSICL` expects, ``_HORIZON`` in the TS-ICL adapter.
TSICL_HORIZON = 8


class FakeTSICL:
  """``tsicl.TSICL`` as :class:`ARForecaster`, read through TS-ICL's call.

  ``forecast`` takes the context targets ``(b, l)`` and the covariates over
  the window and the horizon ``(b, l + H, p)``, and returns the quantiles of
  ``Normal(phi^k z + beta q, ...)`` at step 1, as :class:`ARForecaster`
  does, with ``q`` the first covariate averaged over the whole horizon: a
  later step that carried anything but the query's own value would move the
  forecast. The later steps' quantiles are ``NaN``, so an adapter that read
  them would fail. Every call's ``(inputs, covars)`` is kept in
  :attr:`calls`, and each one is refused unless every horizon column is
  constant or entirely missing.
  """

  calls: ClassVar[list[tuple[torch.Tensor, torch.Tensor]]] = []
  max_context_length = 8192

  def __init__(self, **kwargs: object) -> None:
    del kwargs

  def forecast(
    self,
    *,
    inputs: torch.Tensor,
    covars: torch.Tensor,
    prediction_length: int,
    quantile_levels: list[float],
    **kwargs: object,
  ) -> tuple[None, torch.Tensor]:
    del kwargs
    width = inputs.shape[1]
    assert prediction_length == TSICL_HORIZON
    assert covars.shape[:2] == (len(inputs), width + TSICL_HORIZON)
    horizon = covars[:, width:]
    first = horizon[:, :1].expand_as(horizon)
    assert ((horizon == first) | (horizon.isnan() & first.isnan())).all()
    type(self).calls.append((inputs.clone(), covars.clone()))
    last = int(inputs.isfinite().any(0).nonzero().max())
    lag = width - last
    phi, beta, sigma = ARForecaster.phi, ARForecaster.beta, ARForecaster.sigma
    mean = phi**lag * inputs[:, last].double()
    if covars.shape[2]:
      mean = mean + beta * horizon[:, :, 0].double().mean(1)
    sd = sigma * math.sqrt((1 - phi ** (2 * lag)) / (1 - phi**2))
    levels = torch.tensor(quantile_levels, dtype=torch.float64)
    q = torch.full(
      (len(inputs), 1, TSICL_HORIZON, len(levels)),
      math.nan,
      dtype=torch.float64,
    )
    q[:, 0, 0] = mean[:, None] + sd * normal_quantiles(levels)
    return None, q


@pytest.fixture
def fake_tsicl(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, object]]:
  """Load the TS-ICL adapter against :class:`FakeTSICL`.

  Yields the ``backend_kwargs`` entry naming a checkpoint file that exists.
  The adapter module is imported afresh on the fake and dropped afterwards,
  so neither the fake nor its cached model outlives the test.
  """
  fake = ModuleType("tsicl")
  monkeypatch.setattr(fake, "TSICL", FakeTSICL, raising=False)
  monkeypatch.setitem(sys.modules, "tsicl", fake)
  monkeypatch.delitem(sys.modules, "npcc.core.backends.tsicl", raising=False)
  FakeTSICL.calls = []
  path = tmp_path / "tsicl-v2.ckpt"
  path.touch()
  try:
    yield {"model_path": str(path)}
  finally:
    sys.modules.pop("npcc.core.backends.tsicl", None)


@pytest.fixture(params=["ar-forecaster", "tsicl"])
def one_step_backend(
  request: pytest.FixtureRequest,
) -> Iterator[tuple[str, dict[str, object]]]:
  """A one-step forecaster's registry name and its extra ``backend_kwargs``.

  ``"ar-forecaster"`` is :class:`ARForecaster` itself; ``"tsicl"`` is the
  real TS-ICL adapter on :class:`FakeTSICL`, the same law read through the
  package's call, so a test run on both checks the adapter's call path too.
  """
  if request.param == "tsicl":
    kwargs: dict[str, object] = request.getfixturevalue("fake_tsicl")
    yield "tsicl", kwargs
    return
  request.getfixturevalue("register_ar_forecaster")
  yield "ar-forecaster", {}


@contextlib.contextmanager
def hermetic_backend(name: str = "normal-quantile") -> Iterator[None]:
  """Register :func:`normal_quantile_factory` under ``name`` for a block.

  A context manager rather than only a fixture, so a module-scoped fixture can
  hold the registration for its whole lifetime.
  """
  registry.register_backend(name, normal_quantile_factory)
  try:
    yield
  finally:
    registry._REGISTRY.pop(name, None)


@pytest.fixture
def register_hermetic_backends() -> Iterator[None]:
  """Register the hermetic ``normal-quantile`` backend."""
  with hermetic_backend():
    yield


@pytest.fixture
def register_linear_gaussian_backend() -> Iterator[None]:
  """Register :class:`LinearGaussianBackend` as ``"linear-gaussian"``."""

  def factory(**kwargs: object) -> LinearGaussianBackend:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return LinearGaussianBackend(**cast("MarginOptions", margin))

  registry.register_backend("linear-gaussian", factory)
  try:
    yield
  finally:
    registry._REGISTRY.pop("linear-gaussian", None)


class SkewedShiftBackend(ConditionalMargin):
  """A fixed law, ``Normal(a + b (w - c), 0.7^2)`` on the probit scale.

  ``w`` is the conditioning copula score, the first feature; ``a = 0.8``,
  ``b = 1.2`` and ``c = 0``. The law ignores the data, so neither direction
  is a copula and each disagrees with the other: ``f(v | u)`` shifts ``v``
  by ``u`` and ``f(u | v)`` shifts ``u`` by ``v``. Their average then leaves
  the vine far from normalized, while either direction alone, read in a
  valid order, integrates to one.
  """

  intercept: ClassVar[float] = 0.8
  slope: ClassVar[float] = 1.2
  center: ClassVar[float] = 0.0

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    return None

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    mean = self.intercept + self.slope * (x[:, :1] - self.center)
    return mean + 0.7 * normal_quantiles(alphas)


class MildShiftBackend(SkewedShiftBackend):
  """:class:`SkewedShiftBackend` with ``a = 0.3``, ``b = 1`` and ``c = 0.5``.

  Its directions still disagree, but its orders' densities overlap enough
  for one to serve as the other's importance proposal.
  """

  intercept: ClassVar[float] = 0.3
  slope: ClassVar[float] = 1.0
  center: ClassVar[float] = 0.5


class ContextShiftBackend(SkewedShiftBackend):
  """:class:`SkewedShiftBackend`, shifted by the mean of its other features.

  ``Normal(1.2 w + 0.9 m, 0.7^2)`` on the probit scale, ``w`` the
  conditioning copula score and ``m`` the mean of every feature after it,
  zero where there is none. Under a simplified context those are the
  covariates alone; under the default one, the conditioning-set scores
  too. So the directions of every pair disagree, move with the covariates,
  and tell a simplified vine from a non-simplified one. The intercept is
  zero: added to the covariate's shift, ``SkewedShiftBackend``'s moves a
  first-tree law so far into the tail that the ``eps`` clamp on the pair's
  argument caps its h-function short of one, and the mass a higher tree's
  density puts above that cap, about one percent of an order's, is lost.
  """

  intercept: ClassVar[float] = 0.0
  shift: ClassVar[float] = 0.9

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    quantiles = super()._predict_quantiles(x, alphas)
    if x.shape[1] < 2:
      return quantiles
    return quantiles + self.shift * x[:, 1:].mean(dim=1, keepdim=True)


def _shift_factory(
  backend: type[SkewedShiftBackend], **kwargs: object
) -> SkewedShiftBackend:
  """A registry factory for one of the fixed shift laws."""
  margin = {
    k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
  }
  return backend(**cast("MarginOptions", margin))


@pytest.fixture
def register_skewed_shift_backend() -> Iterator[None]:
  """Register :class:`SkewedShiftBackend` and :class:`MildShiftBackend`.

  As ``"skewed-shift"`` and ``"mild-shift"``.
  """
  names = {"skewed-shift": SkewedShiftBackend, "mild-shift": MildShiftBackend}
  for name, backend in names.items():
    registry.register_backend(name, partial(_shift_factory, backend))
  try:
    yield
  finally:
    for name in names:
      registry._REGISTRY.pop(name, None)


@pytest.fixture
def register_context_shift_backend() -> Iterator[None]:
  """Register :class:`ContextShiftBackend` as ``"context-shift"``."""
  registry.register_backend(
    "context-shift", partial(_shift_factory, ContextShiftBackend)
  )
  try:
    yield
  finally:
    registry._REGISTRY.pop("context-shift", None)


@pytest.fixture
def pair_fit_widths(monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
  """The covariate width every pair-copula fit receives, in fit order.

  ``None`` for a fit handed no covariates. The vine's edges are fitted through
  ``RosenblattBicop.fit``, so recording there sees what each edge conditions
  on, whichever level -- vine or distribution -- started the fit.
  """
  from pyvinecopulib.core import ControlsLike

  from npcc.core import RosenblattBicop

  widths: list[int | None] = []
  original_fit = RosenblattBicop.fit

  def record_fit(
    self: RosenblattBicop,
    uv: torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    var_types: list[str] | None = None,
    x: torch.Tensor | None = None,
  ) -> RosenblattBicop:
    widths.append(None if x is None else int(x.shape[1]))
    return original_fit(self, uv, controls, var_types=var_types, x=x)

  monkeypatch.setattr(RosenblattBicop, "fit", record_fit)
  return widths
