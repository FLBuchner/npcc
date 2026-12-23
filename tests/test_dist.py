"""Original-scale distributions over either decomposition of the copula."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import Kde1d, VinedistBase

from npcc.core import (
  ConditionalMargin,
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattVinecop,
  create_backend,
)
from npcc.core._placement import resolve_device
from tests.conftest import (
  LinearGaussianBackend,
  NormalQuantileBackend,
  hermetic_backend,
)


def make_structure() -> RVineStructure:
  return RVineStructure.from_order([1, 2, 3])


def make_data() -> torch.Tensor:
  generator = torch.Generator(device="cpu")
  generator.manual_seed(42)
  return (
    2.0
    * torch.rand(
      (40, 3),
      generator=generator,
      dtype=torch.float64,
    )
    - 1.0
  )


def make_controls(
  backend: str = "normal-quantile",
) -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend=backend,
    device="cpu",
  )


def make_distribution(
  controls: FitControlsRosenblattVinecop,
) -> RosenblattDist:
  structure = make_structure()
  margins = [
    create_backend(
      controls.backend,
      transform="identity",
      quantile_table_config=controls.quantile_table_config
      or QuantileTableConfig(),
      eps=controls.eps,
      device=controls.device,
      batch_size=controls.batch_size,
      backend_kwargs=controls.backend_kwargs,
    )
    for _ in range(structure.dim)
  ]
  vinecop = RosenblattVinecop(
    None,
    structure,
    device=controls.device,
  )
  return RosenblattDist(vinecop, margins)


def fit_distribution(
  register_hermetic_backends: None,
  *,
  backend: str = "normal-quantile",
  x: torch.Tensor | None = None,
) -> RosenblattDist:
  controls = make_controls(backend)
  distribution = make_distribution(controls)
  return distribution.fit(make_data(), controls, x=x)


def test_rosenblatt_dist_subclasses_vinedist_base() -> None:
  """A distribution outside ``VinedistBase`` loses the inherited surface."""
  assert issubclass(RosenblattDist, VinedistBase)


def test_constructor_binds_fixed_parts(
  register_hermetic_backends: None,
) -> None:
  """The constructor must bind the copula and one margin per variable as given,
  not re-derive either from a default."""
  controls = make_controls()
  distribution = make_distribution(controls)

  assert distribution.dim == 3
  assert len(distribution.margins) == 3
  assert isinstance(distribution.vinecop, RosenblattVinecop)
  assert distribution.vinecop.structure == make_structure()


def test_fit_fits_one_independent_margin_per_column(
  register_hermetic_backends: None,
) -> None:
  """A single margin standing for every variable must be copied per column,
  or the last column's fit would overwrite the others."""
  distribution = fit_distribution(register_hermetic_backends)

  assert all(
    isinstance(margin, ConditionalMargin) and margin.is_fitted
    for margin in distribution.margins
  )
  assert len({id(margin) for margin in distribution.margins}) == 3


def test_fit_uses_one_backend_for_margins_and_pairs(
  register_hermetic_backends: None,
) -> None:
  """The configured backend reaches the margins and every pair, not the default.

  Registered under a second name, so a pair that fell back to the controls'
  default backend would be told apart from one that read the configured one.
  """
  with hermetic_backend("normal-quantile-configured"):
    distribution = fit_distribution(
      register_hermetic_backends, backend="normal-quantile-configured"
    )

  for margin in distribution.margins:
    assert isinstance(margin, NormalQuantileBackend)

  vinecop = distribution.vinecop
  assert isinstance(vinecop, RosenblattVinecop)
  assert all(
    pair.backend == "normal-quantile-configured"
    for row in vinecop.pair_copulas
    for pair in row
  )


def test_marginal_cdf_is_probability_integral_transform(
  register_hermetic_backends: None,
) -> None:
  """``marginal_cdf`` must apply each margin to its own column, in order."""
  distribution = fit_distribution(register_hermetic_backends)
  y = torch.tensor(
    [
      [-1.0, 0.0, 1.0],
      [0.5, -0.5, 0.0],
    ],
    dtype=torch.float64,
  )

  result = distribution.marginal_cdf(y)
  expected = torch.distributions.Normal(0.0, 1.0).cdf(y)

  torch.testing.assert_close(result, expected)


def test_joint_pdf_matches_sklar_factorization(
  register_hermetic_backends: None,
) -> None:
  """The joint density must be the copula density at the margins' transforms
  times the marginal densities, with neither factor dropped nor doubled."""
  distribution = fit_distribution(register_hermetic_backends)
  y = torch.tensor(
    [
      [-0.5, 0.0, 0.5],
      [0.5, -0.5, 0.0],
    ],
    dtype=torch.float64,
  )

  u = distribution.marginal_cdf(y)
  copula_density = distribution.vinecop.pdf(u)
  margin_density = torch.distributions.Normal(0.0, 1.0).log_prob(y).exp()
  expected = copula_density * margin_density.prod(dim=1)

  torch.testing.assert_close(distribution.pdf(y), expected)


def test_conditional_fit_and_pdf_return_tensors(
  register_hermetic_backends: None,
) -> None:
  """Covariates must reach both halves, and the density come back as one
  ``float64`` value per row on the estimator's device."""
  generator = torch.Generator(device="cpu")
  generator.manual_seed(43)
  x = torch.randn(
    (40, 2),
    generator=generator,
    dtype=torch.float64,
  )
  distribution = fit_distribution(register_hermetic_backends, x=x)

  result = distribution.pdf(make_data()[:5], x=x[:5])

  assert result.shape == (5,)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"


def test_rosenblatt_round_trip(
  register_hermetic_backends: None,
) -> None:
  """The inverse Rosenblatt transform must undo the transform on the original
  scale, through margins and copula alike."""
  distribution = fit_distribution(register_hermetic_backends)
  y = make_data()[:5]

  transformed = distribution.rosenblatt(y)
  recovered = distribution.inverse_rosenblatt(transformed)

  torch.testing.assert_close(recovered, y, atol=1e-8, rtol=1e-8)


def test_unconditional_sample_returns_original_scale_tensor(
  register_hermetic_backends: None,
) -> None:
  """Draws must be on the original scale, shaped ``(n, d)``, and reproducible
  from their seeds."""
  distribution = fit_distribution(register_hermetic_backends)

  first = distribution.sample(8, seeds=[42])
  second = distribution.sample(8, seeds=[42])

  assert first.shape == (8, 3)
  assert first.dtype == torch.float64
  assert first.device.type == "cpu"
  torch.testing.assert_close(first, second)
  assert torch.all((first >= -2.0) & (first <= 2.0))


def test_numpy_margins_still_give_torch_draws(
  register_hermetic_backends: None,
) -> None:
  """A distribution answers in torch whatever namespace its margins use.

  pyvinecopulib's ``Kde1d`` answers in NumPy, and the marginal transforms
  upstream answer in the margins' namespace, so the draws, the inverse
  Rosenblatt transform and the marginal CDF of such a distribution came back
  as NumPy arrays from a torch estimator.
  """
  del register_hermetic_backends
  distribution = RosenblattDist(
    RosenblattVinecop(None, make_structure()), Kde1d()
  ).fit(make_data(), make_controls())

  draws = distribution.sample(8, seeds=[42])
  u = distribution.marginal_cdf(make_data())

  for value in (draws, u, distribution.inverse_rosenblatt(u)):
    assert isinstance(value, torch.Tensor)
    assert value.dtype == torch.float64
    assert value.device.type == "cpu"
  assert draws.shape == (8, 3)


def test_fit_places_foreign_data_on_the_controls_device(
  register_hermetic_backends: None,
) -> None:
  """Anything ``torch.as_tensor`` accepts is accepted, and placed.

  The placement comes from the controls, not from the data. Every other part
  of the lane is built from the controls -- the margins through
  ``create_backend``, the vine through its own ``device`` -- so reading it off
  the observations would leave the margins on the caller's device while the
  pair copulas went to the controls', and the first concatenation of the two
  would fail.
  """
  controls = make_controls()
  distribution = make_distribution(controls)

  # NumPy in, and integer-valued, so the dtype has to be imposed too.
  fitted = distribution.fit(
    make_data().numpy(),
    controls,
  )

  expected = resolve_device(controls.device)
  sample = fitted.sample(4, seeds=[1])

  assert sample.dtype is torch.float64
  assert sample.device == expected


def test_fit_rejects_dimension_mismatch(
  register_hermetic_backends: None,
) -> None:
  """Data of the wrong width must be refused before any margin is refitted."""
  controls = make_controls()
  distribution = make_distribution(controls)
  y = torch.ones((10, 2), dtype=torch.float64)

  with pytest.raises(ValueError, match="has 3 variables"):
    distribution.fit(y, controls)


def test_fit_rejects_covariate_row_mismatch(
  register_hermetic_backends: None,
) -> None:
  """Covariates with a row count other than the data's must be refused, not
  broadcast."""
  controls = make_controls()
  distribution = make_distribution(controls)
  y = torch.ones((10, 3), dtype=torch.float64)
  x = torch.ones((9, 2), dtype=torch.float64)

  with pytest.raises(ValueError, match="x must have one row per observation"):
    distribution.fit(y, controls, x=x)


def test_fit_rejects_weights_carried_in_the_controls(
  register_hermetic_backends: None,
) -> None:
  """A vine that cannot weight must say so, or it returns the unweighted fit.

  Weights stopped being a ``fit`` argument and now ride in the controls, so
  the refusal moved onto ``RosenblattVinecop.supports_weights``. That flag
  defaults to ``True`` on ``VinecopBase``; without the override this call
  fitted and silently discarded the weights.
  """
  distribution = make_distribution(make_controls())

  class WeightedControls:
    weights = torch.ones(30, dtype=torch.float64)

    def to_dict(self) -> dict[str, object]:
      return {"backend": "normal-quantile", "device": "cpu"}

  with pytest.raises(TypeError, match="honors no observation weights"):
    distribution.fit(make_data(), WeightedControls())


def test_conditional_sample_returns_tensor(
  register_hermetic_backends: None,
) -> None:
  """Conditional draws must give one row per covariate row, as ``float64`` on
  the estimator's device."""
  generator = torch.Generator(device="cpu")
  generator.manual_seed(43)
  x = torch.randn(
    (40, 2),
    generator=generator,
    dtype=torch.float64,
  )
  distribution = fit_distribution(register_hermetic_backends, x=x)

  result = distribution.sample(5, x=x[:5], seeds=[42])

  assert result.shape == (5, 3)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"


class _RecordingMargin(ConditionalMargin):
  """A margin that records the column it was fitted on, and nothing else.

  The hermetic normal backend ignores its data, so no fitted quantity of its
  varies by column -- which is exactly what a sharing bug would look like. This
  records the responses instead, so "each margin saw its own column" is
  checkable directly.
  """

  def __init__(self) -> None:
    super().__init__(transform="identity", device="cpu")
    self.seen: torch.Tensor | None = None

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    self.seen = z.clone()

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    return (2.0 * alphas - 1.0).unsqueeze(0).expand(x.shape[0], -1).clone()


def test_one_unfitted_margin_is_not_shared_across_variables(
  register_hermetic_backends: None,
) -> None:
  """One margin standing for every variable is copied, not aliased.

  Estimating a margin mutates it, so a single unfitted margin passed for a
  3-dimensional copula used to be fitted once per column with each fit
  overwriting the last, leaving every variable on the last column's fit.
  ``VinedistBase._bind_dist`` now ``unshare``s an unfitted one, and
  ``_reestimate`` does the same before refitting per column.
  """
  del register_hermetic_backends

  controls = make_controls()
  structure = make_structure()
  one_margin = _RecordingMargin()
  assert not one_margin.is_fitted

  distribution = RosenblattDist(
    RosenblattVinecop(None, structure, device=controls.device),
    one_margin,
  )

  margins = distribution.margins
  assert len(margins) == structure.dim
  assert len({id(margin) for margin in margins}) == structure.dim

  data = make_data()
  distribution.fit(data, controls)

  for j, margin in enumerate(distribution.margins):
    assert isinstance(margin, _RecordingMargin)
    assert margin.seen is not None
    torch.testing.assert_close(margin.seen, data[:, j])


def test_fit_threads_covariates_through_to_every_pair(
  register_hermetic_backends: None,
  pair_fit_widths: list[int | None],
) -> None:
  """A conditional distribution fit must reach the copula half, not just the margins.

  ``VinedistBase`` forwards ``x`` to the copula only when the copula declares
  ``supports_covariates``, and re-estimates in place through
  ``_reestimate_copula``. That is two hops that a downstream class can get
  wrong silently -- the fit would succeed, the margins would read ``x``, and
  every pair copula would be estimated unconditionally under a conditional
  name.

  The widths pin the non-simplified assembly as well: two tree-zero edges see
  the two external covariates, and the tree-one edge sees its one
  conditioning value first and the covariates after.
  """
  controls = make_controls()
  distribution = make_distribution(controls)
  data = make_data()
  x = torch.randn(
    (data.shape[0], 2),
    generator=torch.Generator(device="cpu").manual_seed(7),
    dtype=torch.float64,
  )

  distribution.fit(data, controls, x=x)

  assert pair_fit_widths == [2, 2, 3]


def test_fit_without_covariates_hands_the_pairs_none(
  register_hermetic_backends: None,
  pair_fit_widths: list[int | None],
) -> None:
  """The counterpart: an unconditional fit must not fabricate a covariate block."""
  controls = make_controls()
  distribution = make_distribution(controls)

  distribution.fit(make_data(), controls)

  assert pair_fit_widths == [None, None, 1]


def _linear_margins(
  n_vars: int, *, pit_folds: int = 5
) -> list[ConditionalMargin]:
  return [
    LinearGaussianBackend(
      transform="identity", device="cpu", pit_folds=pit_folds
    )
    for _ in range(n_vars)
  ]


def _dependent_data(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
  """Original-scale data whose location and dependence move with ``x``."""
  gen = torch.Generator().manual_seed(seed)
  x = torch.randn(n, 2, generator=gen, dtype=torch.float64)
  z = torch.randn(n, 3, generator=gen, dtype=torch.float64)
  return z + 0.8 * z[:, [0]] + x[:, [0]], x


@pytest.mark.parametrize("pit_folds", [1, 5])
def test_the_copula_is_fitted_on_the_out_of_fold_transforms(
  register_linear_gaussian_backend: None,
  monkeypatch: pytest.MonkeyPatch,
  pit_folds: int,
) -> None:
  """The copula half sees each margin's ``fitted_cdf``, not its in-sample cdf.

  In-sample transforms of a backend that has the response in its context
  are under-dispersed, crowded toward ``0.5``, and a copula fitted on them
  overstates the dependence it can predict. With one fold the two coincide:
  every row is read in sample.
  """
  y, x = _dependent_data(80)
  seen: list[torch.Tensor] = []
  original = RosenblattChaincop.fit

  def record(
    self: RosenblattChaincop, u: torch.Tensor, /, *args: Any, **kwargs: Any
  ) -> RosenblattChaincop:
    seen.append(torch.as_tensor(u).clone())
    return original(self, u, *args, **kwargs)

  monkeypatch.setattr(RosenblattChaincop, "fit", record)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  dist = RosenblattDist(
    RosenblattChaincop([2, 3, 1]), _linear_margins(3, pit_folds=pit_folds)
  ).fit(y, controls, x=x)

  expected = torch.stack(
    [cast("ConditionalMargin", m).fitted_cdf() for m in dist.margins], dim=1
  )
  assert len(seen) == 1
  torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
  in_sample = dist.copula_layout(y, x=x)
  if pit_folds == 1:
    torch.testing.assert_close(seen[0], in_sample, rtol=0, atol=1e-12)
  else:
    assert not torch.allclose(seen[0], in_sample)


def test_fitted_copula_data_refuses_margins_fitted_on_other_rows(
  register_linear_gaussian_backend: None,
) -> None:
  """Transforms of other rows than ``y``'s are refused, not paired with them.

  The fitted transforms are those of the rows the margin was fitted on; set
  beside another sample they would give the copula mismatched rows.
  """
  y, x = _dependent_data(40)
  margins = [
    m.fit(y[:30, j], x=x[:30]) for j, m in enumerate(_linear_margins(3))
  ]
  with pytest.raises(ValueError, match="fitted on the 40 rows of y"):
    RosenblattDist.fitted_copula_data(margins, y, x=x)
  with pytest.raises(ValueError, match=r"must have shape \(n, 3\)"):
    RosenblattDist.fitted_copula_data(margins, y[:, :2], x=x)


@pytest.mark.parametrize("decomposition", ["chain", "vine"])
def test_a_distribution_hosts_either_decomposition(
  register_linear_gaussian_backend: None, decomposition: str
) -> None:
  """A chain and a vine fit and evaluate through the same distribution.

  The base class reads a vine's ``structure`` in places; a chain has none,
  so any of those reached by fit, density, draws or the transforms would
  break the decomposition the class claims to host. The joint log-density
  must be Sklar's sum: the copula's at the marginal transforms plus the
  margins'.
  """
  y, x = _dependent_data(120)
  copula: RosenblattChaincop | RosenblattVinecop = (
    RosenblattChaincop([3, 1, 2])
    if decomposition == "chain"
    else RosenblattVinecop(None, RVineStructure.from_order([3, 1, 2]))
  )
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  dist = RosenblattDist(copula, _linear_margins(3)).fit(y, controls, x=x)
  assert dist.copula is copula
  test_y, test_x = _dependent_data(20, seed=1)

  u = dist.copula_layout(test_y, x=test_x)
  margins = sum(
    cast("ConditionalMargin", m).logpdf(test_y[:, j], x=test_x)
    for j, m in enumerate(dist.margins)
  )
  torch.testing.assert_close(
    dist.logpdf(test_y, x=test_x),
    copula.logpdf(u, x=test_x) + margins,
    rtol=1e-10,
    atol=1e-10,
  )
  w = dist.rosenblatt(test_y, x=test_x)
  torch.testing.assert_close(
    dist.inverse_rosenblatt(w, x=test_x), test_y, rtol=1e-6, atol=1e-6
  )
  draws = dist.sample(20, x=test_x, seeds=[3])
  assert draws.shape == (20, 3)
  assert torch.isfinite(draws).all()


def test_select_is_refused_before_any_margin_moves(
  register_hermetic_backends: None,
) -> None:
  """``select`` must refuse up front, leaving the fitted margins as they were.

  The inherited method refits every margin in place and only then asks the
  copula to re-select, which a Rosenblatt copula cannot: it would fail with
  the margins already changed and the copula fitted on other transforms.
  """
  distribution = fit_distribution(register_hermetic_backends)
  margins = list(distribution.margins)

  with pytest.raises(NotImplementedError, match="select_structure"):
    distribution.select(make_data() + 1.0, make_controls())

  assert all(a is b for a, b in zip(distribution.margins, margins, strict=True))
