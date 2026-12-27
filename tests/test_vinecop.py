from collections.abc import Callable

import pytest
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import (
  BicopLike,
  ConditioningContext,
  IndependenceBicop,
  NonSimplifiedContext,
  SimplifiedContext,
  VinecopBase,
)

from npcc import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  RosenblattBicop,
  RosenblattVinecop,
)


def random_tensor(
  shape: tuple[int, ...],
  *,
  low: float,
  high: float,
  seed: int,
) -> torch.Tensor:
  """Return reproducible float64 data without changing global RNG state."""
  generator = torch.Generator(device="cpu")
  generator.manual_seed(seed)
  values = torch.rand(shape, generator=generator, dtype=torch.float64)
  return low + (high - low) * values


def make_structure() -> RVineStructure:
  return RVineStructure.from_order([1, 2, 3])


def make_pairs() -> list[list[RosenblattBicop]]:
  return [
    [
      RosenblattBicop(FitControlsRosenblattBicop(device="cpu")),
      RosenblattBicop(FitControlsRosenblattBicop(device="cpu")),
    ],
    [RosenblattBicop(FitControlsRosenblattBicop(device="cpu"))],
  ]


def make_controls() -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend="normal-quantile",
    device="cpu",
  )


def fit_vine(
  u: torch.Tensor,
  *,
  x: torch.Tensor | None = None,
  context: ConditioningContext[torch.Tensor] | None = None,
) -> RosenblattVinecop:
  vine = RosenblattVinecop(
    None, make_structure(), device="cpu", context=context
  )
  return vine.fit(u, make_controls(), x=x)


@pytest.fixture
def fitted_vine(
  register_hermetic_backends: None,
) -> RosenblattVinecop:
  u = random_tensor((40, 3), low=0.1, high=0.9, seed=42)
  return fit_vine(u)


def test_the_vine_declares_that_it_honors_no_weights() -> None:
  """`VinecopBase` defaults `supports_weights` to True, and this vine is not.

  Weights ride in the controls now rather than in a `fit` argument, and
  `reject_weights` reads this flag to decide. Left at the default, a weighted
  controls object would be accepted and the unweighted fit returned.
  """
  assert RosenblattVinecop.supports_weights is False


def test_rosenblatt_vinecop_subclass_vinecop_base() -> None:
  assert issubclass(RosenblattVinecop, VinecopBase)


def test_constructor_binds_structure_and_pairs() -> None:
  structure = make_structure()
  pairs = make_pairs()

  vine = RosenblattVinecop(pairs, structure)

  assert vine.dim == 3
  assert vine.trunc_lvl == 2
  assert vine.order == (1, 2, 3)
  assert vine.supports_covariates is True
  assert isinstance(vine._context, NonSimplifiedContext)
  assert vine.get_pair_copula(0, 1) is pairs[0][1]
  assert vine.get_pair_copula(1, 0) is pairs[1][0]


def test_constructor_creates_unfitted_vine() -> None:
  vine = RosenblattVinecop(None, make_structure(), device="cpu")

  assert vine.pair_copulas == []
  assert vine._device == torch.device("cpu")
  assert isinstance(vine._context, NonSimplifiedContext)


def test_constructor_rejects_wrong_tree_count() -> None:
  with pytest.raises(ValueError, match="has 1 trees, expected 2"):
    RosenblattVinecop([[RosenblattBicop()]], make_structure())


def test_constructor_rejects_wrong_edge_count() -> None:
  pairs = [[RosenblattBicop()], [RosenblattBicop()]]

  with pytest.raises(ValueError, match="tree 0 has 1 edges, expected 2"):
    RosenblattVinecop(pairs, make_structure())


def test_constructor_copies_pair_rows() -> None:
  pairs = make_pairs()
  vine = RosenblattVinecop(pairs, make_structure())

  pairs[0].clear()

  assert len(vine.pair_copulas[0]) == 2


def test_constructor_infers_pair_device() -> None:
  vine = RosenblattVinecop(make_pairs(), make_structure())

  assert vine._device == torch.device("cpu")


def test_constructor_rejects_mixed_pair_devices() -> None:
  pairs = make_pairs()
  pairs[0][1]._device = torch.device("cuda:0")

  with pytest.raises(ValueError, match="must use the same device"):
    RosenblattVinecop(pairs, make_structure())


def test_constructor_rejects_explicit_device_mismatch() -> None:
  with pytest.raises(ValueError, match="does not match"):
    RosenblattVinecop(
      make_pairs(),
      make_structure(),
      device="cuda:0",
    )


def test_fit_installs_pair_copulas(
  register_hermetic_backends: None,
) -> None:
  u = random_tensor((40, 3), low=0.1, high=0.9, seed=42)

  vine = fit_vine(u)

  assert [len(row) for row in vine.pair_copulas] == [2, 1]
  assert vine._device == torch.device("cpu")

  for row in vine.pair_copulas:
    for pair in row:
      assert pair.v_given_ux_._fitted is True
      assert pair.u_given_vx_._fitted is True


@pytest.mark.parametrize(
  ("context", "expected_widths"),
  [
    (None, [2, 2, 3]),
    (NonSimplifiedContext(), [2, 2, 3]),
    (SimplifiedContext(), [2, 2, 2]),
  ],
  ids=["default", "non-simplified", "simplified"],
)
def test_fit_assembles_the_requested_context(
  register_hermetic_backends: None,
  pair_fit_widths: list[int | None],
  context: ConditioningContext[torch.Tensor] | None,
  expected_widths: list[int],
) -> None:
  """A tree-2 pair must see ``[u_D, x]`` or ``x`` alone, as the context says.

  Guards both directions: a supplied context that the constructor drops, which
  would make a simplified vine silently condition on ``u_D``, and a default
  that stops being non-simplified.
  """
  u = random_tensor((40, 3), low=0.1, high=0.9, seed=42)
  x = random_tensor((40, 2), low=-1.0, high=1.0, seed=43)

  fit_vine(u, x=x, context=context)

  assert pair_fit_widths == expected_widths


def test_sample_is_seeded_and_on_configured_device(
  fitted_vine: RosenblattVinecop,
) -> None:
  first = fitted_vine.sample(8, seeds=[42])
  second = fitted_vine.sample(8, seeds=[42])

  assert first.shape == (8, 3)
  assert first.dtype == torch.float64
  assert first.device.type == "cpu"
  assert torch.equal(first, second)
  assert torch.all((first > 0.0) & (first < 1.0))


def test_sample_qrng_is_reproducible(
  fitted_vine: RosenblattVinecop,
) -> None:
  first = fitted_vine.sample(8, qrng=True, seeds=[42])
  second = fitted_vine.sample(8, qrng=True, seeds=[42])

  assert first.shape == (8, 3)
  assert first.dtype == torch.float64
  assert first.device.type == "cpu"
  assert torch.equal(first, second)


def test_pdf_returns_torch_tensor(
  fitted_vine: RosenblattVinecop,
) -> None:
  u = random_tensor((5, 3), low=0.2, high=0.8, seed=42)

  result = fitted_vine.pdf(u)

  assert result.shape == (5,)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"
  assert torch.isfinite(result).all()
  assert torch.all(result > 0.0)


def test_rosenblatt_inverse_round_trip(
  fitted_vine: RosenblattVinecop,
) -> None:
  u = random_tensor((5, 3), low=0.2, high=0.8, seed=42)

  transformed = fitted_vine.rosenblatt(u)
  recovered = fitted_vine.inverse_rosenblatt(transformed)

  torch.testing.assert_close(recovered, u, atol=1e-8, rtol=1e-8)


def test_loglik_matches_summed_log_pdf(
  fitted_vine: RosenblattVinecop,
) -> None:
  u = random_tensor((5, 3), low=0.2, high=0.8, seed=42)

  density = fitted_vine.pdf(u)
  result = fitted_vine.loglik(u)
  expected = torch.log(density).sum()

  torch.testing.assert_close(result, expected)


def test_pdf_with_covariates(
  register_hermetic_backends: None,
) -> None:
  train_u = random_tensor((40, 3), low=0.1, high=0.9, seed=42)
  train_x = random_tensor((40, 2), low=-1.0, high=1.0, seed=43)
  query_u = random_tensor((5, 3), low=0.2, high=0.8, seed=44)
  query_x = random_tensor((5, 2), low=-1.0, high=1.0, seed=45)
  vine = fit_vine(train_u, x=train_x)

  result = vine.pdf(query_u, x=query_x)

  assert result.shape == (5,)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"


def test_cdf_returns_torch_tensor(
  fitted_vine: RosenblattVinecop,
) -> None:
  query = random_tensor((3, 3), low=0.2, high=0.8, seed=42)

  result = fitted_vine.cdf(query, N=64, seeds=[42])

  assert result.shape == (3,)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"
  assert torch.all((result >= 0.0) & (result <= 1.0))


def test_sample_conditional_returns_torch_tensor(
  fitted_vine: RosenblattVinecop,
) -> None:
  u_cond = torch.tensor([[0.3], [0.5], [0.7]], dtype=torch.float64)

  result = fitted_vine.sample_conditional(u_cond, seeds=[42])

  assert result.shape == (3, 3)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"
  torch.testing.assert_close(result[:, 2], u_cond[:, 0])


def test_fit_rejects_structure_dimension_mismatch(
  register_hermetic_backends: None,
) -> None:
  u = torch.full((10, 2), 0.5, dtype=torch.float64)
  vine = RosenblattVinecop(None, make_structure(), device="cpu")

  with pytest.raises(ValueError, match=r"u must have shape \(n, 3\)"):
    vine.fit(u, make_controls())


def test_fit_rejects_covariate_row_mismatch(
  register_hermetic_backends: None,
) -> None:
  u = torch.full((10, 3), 0.5, dtype=torch.float64)
  x = torch.full((9, 1), 0.5, dtype=torch.float64)
  vine = RosenblattVinecop(None, make_structure(), device="cpu")

  with pytest.raises(
    ValueError,
    match="x must have one row per observation",
  ):
    vine.fit(u, make_controls(), x=x)


def test_cdf_rejects_external_covariates(
  fitted_vine: RosenblattVinecop,
) -> None:
  u = torch.full((10, 3), 0.5, dtype=torch.float64)
  x = torch.full((10, 1), 0.5, dtype=torch.float64)

  with pytest.raises(NotImplementedError, match="Conditional cdf"):
    fitted_vine.cdf(u, x=x, N=32)


def test_sample_conditional_rejects_reorientation(
  fitted_vine: RosenblattVinecop,
) -> None:
  u_cond = torch.tensor([[0.4], [0.6]], dtype=torch.float64)

  with pytest.raises(NotImplementedError, match="non-simplified"):
    fitted_vine.sample_conditional(
      u_cond,
      conditioning_set=[1],
      seeds=[42],
    )


def test_sample_with_covariates_returns_torch_tensor(
  register_hermetic_backends: None,
) -> None:
  train_u = random_tensor((40, 3), low=0.1, high=0.9, seed=42)
  train_x = random_tensor((40, 2), low=-1.0, high=1.0, seed=43)
  query_x = random_tensor((5, 2), low=-1.0, high=1.0, seed=44)
  vine = fit_vine(train_u, x=train_x)

  result = vine.sample(5, x=query_x, seeds=[42])

  assert result.shape == (5, 3)
  assert result.dtype == torch.float64
  assert result.device.type == "cpu"


def test_set_pair_copulas_calls_the_invalidation_hook() -> None:
  """Installing pairs drops anything memoized from the previous ones.

  ``set_pair_copulas`` is the one path where the pairs change while the
  structure stays, so ``_bind_vine``'s own reset does not cover it and the base
  asks the implementation to invalidate. Nothing in the suite calls
  ``set_pair_copulas`` otherwise, so a regression that dropped the call would
  be invisible -- and unobservable behaviorally, since this vine's context
  assembles conditioning and therefore never builds batched state to drop.
  """
  calls: list[int] = []

  class RecordingVinecop(RosenblattVinecop):
    def _invalidate_batched(self) -> None:
      calls.append(1)
      super()._invalidate_batched()

  vine = RecordingVinecop(None, make_structure(), device="cpu")
  before = len(calls)

  pairs: list[list[BicopLike[torch.Tensor]]] = [
    list(row) for row in make_pairs()
  ]
  vine.set_pair_copulas(pairs)

  assert len(calls) == before + 1
  assert vine._batched is None


def test_reusing_quantile_tables_changes_no_vine_density(
  register_linear_gaussian_backend: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A vine's density must be bitwise the same with tables reused or not.

  Each margin keeps its last quantile table for a repeat read at the same
  rows; a key that let one answer for other rows would move the density, and
  a key that never matched would cost the backend calls it exists to save.
  """
  u = random_tensor((80, 4), low=0.05, high=0.95, seed=7)
  u[:, 1] = 0.5 * u[:, 1] + 0.4 * u[:, 0]
  x = random_tensor((80, 1), low=0.0, high=1.0, seed=8)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", device="cpu"
  )
  vine = RosenblattVinecop(
    None,
    RVineStructure.from_order([1, 2, 3, 4]),
    device="cpu",
    context=NonSimplifiedContext(),
  ).fit(u, controls, x=x)
  test_u = random_tensor((50, 4), low=0.05, high=0.95, seed=9)
  test_x = random_tensor((50, 1), low=0.0, high=1.0, seed=10)

  hits: list[bool] = []
  predict = ConditionalMargin._predict_quantile_table

  def counted(
    self: ConditionalMargin, x: torch.Tensor, **kwargs: object
  ) -> object:
    last = self._last_table
    hits.append(last is not None and torch.equal(last[0], x))
    return predict(self, x, **kwargs)  # ty: ignore[invalid-argument-type] - forwards the caller's own keywords

  monkeypatch.setattr(ConditionalMargin, "_predict_quantile_table", counted)
  with torch.inference_mode():
    reused = vine.logpdf(test_u, x=test_x)

  def fresh(
    self: ConditionalMargin, x: torch.Tensor, **kwargs: object
  ) -> object:
    self._last_table = None
    return predict(self, x, **kwargs)  # ty: ignore[invalid-argument-type] - forwards the caller's own keywords

  monkeypatch.setattr(ConditionalMargin, "_predict_quantile_table", fresh)
  with torch.inference_mode():
    recomputed = vine.logpdf(test_u, x=test_x)
  torch.testing.assert_close(reused, recomputed, rtol=0.0, atol=0.0)
  assert any(hits)


def _plain_fit_edge(
  controls: FitControlsRosenblattVinecop,
) -> Callable[..., RosenblattBicop]:
  """A pair fitter of the caller's own, which the cascade reads in sample."""

  def fit_edge(
    tree: int, edge: int, u_e: torch.Tensor, x_e: torch.Tensor | None = None
  ) -> RosenblattBicop:
    del tree, edge
    return RosenblattBicop().fit(u_e, controls, x=x_e)

  return fit_edge


def _same_pairs(
  a: RosenblattVinecop, b: RosenblattVinecop, *, covariates: int = 0
) -> None:
  """Both vines answer alike, and their pairs hold the same fitted readings."""
  u = random_tensor((7, a.d), low=0.1, high=0.9, seed=9)
  x = (
    random_tensor((7, covariates), low=-1.0, high=1.0, seed=10)
    if covariates
    else None
  )
  torch.testing.assert_close(a.pdf(u, x=x), b.pdf(u, x=x))
  for tree, (row_a, row_b) in enumerate(
    zip(a.pair_copulas, b.pair_copulas, strict=True)
  ):
    for edge, (pa, pb) in enumerate(zip(row_a, row_b, strict=True)):
      for read in (
        RosenblattBicop.fitted_hfunc1,
        RosenblattBicop.fitted_hfunc2,
      ):
        torch.testing.assert_close(
          read(pa), read(pb), msg=f"tree {tree}, edge {edge}"
        )


def test_in_sample_default_fit_is_the_plain_cascade(
  register_linear_gaussian_backend: None,
) -> None:
  """With one fold, the out-of-fold cascade must be upstream's, pair for pair.

  ``pit_folds=1`` reads every training row in sample, so the default fitter
  must hand the next tree what the plain cascade does -- ``hfunc1`` for
  ``hfunc1`` and ``hfunc2`` for ``hfunc2``. A swapped direction, or a
  reading at the wrong rows, would fit the second tree on other data.
  """
  structure = RVineStructure.from_order([2, 4, 1, 3])
  u = random_tensor((60, 4), low=0.05, high=0.95, seed=3)
  x = random_tensor((60, 1), low=-1.0, high=1.0, seed=4)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu", pit_folds=1
  )

  default = RosenblattVinecop(None, structure, device="cpu").fit(
    u, controls, x=x
  )
  plain = RosenblattVinecop(None, structure, device="cpu").fit(
    u, controls, x=x, fit_edge=_plain_fit_edge(controls)
  )

  _same_pairs(default, plain, covariates=1)


def test_from_data_fits_the_vine_it_evaluates(
  register_linear_gaussian_backend: None,
) -> None:
  """``from_data`` must fit along the non-simplified context, out of fold.

  Upstream's factory fits a simplified vine and wraps its pairs in a
  non-simplified one, whose pairs then meet a wider conditioning matrix than
  they were fitted on; and it fits through ``_resolve_fit_edge``, which is
  where the out-of-fold reading must be installed for it too.
  """
  structure = RVineStructure.from_order([2, 4, 1, 3])
  u = random_tensor((60, 4), low=0.05, high=0.95, seed=3)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )

  built = RosenblattVinecop.from_data(u, controls, structure=structure)
  fitted = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)

  assert isinstance(built._context, NonSimplifiedContext)
  _same_pairs(built, fitted)
  with pytest.raises(NotImplementedError, match="select_structure"):
    RosenblattVinecop.from_data(u, controls)


def test_select_is_refused_before_any_pair_is_fitted(
  register_linear_gaussian_backend: None, monkeypatch: pytest.MonkeyPatch
) -> None:
  """``select`` must refuse at once, leaving the vine as it was.

  A Rosenblatt pair can be flipped, so upstream's selection would no
  longer refuse it: it would fit a pair, two backend regressions, on every
  candidate edge, a path that is neither supported nor tested, and replace
  the vine's structure and pairs with its result. The refusal must name
  the class and the way out, and fire before a single pair is fitted.
  """
  structure = RVineStructure.from_order([2, 4, 1, 3])
  u = random_tensor((60, 4), low=0.05, high=0.95, seed=3)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  vine = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)
  before = vine.logpdf(u)
  fits: list[int] = []

  def counted(self: RosenblattBicop, *args: object, **kwargs: object) -> None:
    del self, args, kwargs
    fits.append(1)
    raise AssertionError("select must not fit a pair")

  monkeypatch.setattr(RosenblattBicop, "fit", counted)
  with pytest.raises(
    NotImplementedError,
    match=r"RosenblattVinecop\.select must not be called.*select_structure",
  ):
    vine.select(u, controls)
  assert not fits
  assert str(vine.structure) == str(structure)
  assert torch.equal(vine.logpdf(u), before)


def test_fit_level_pairs_are_read_out_of_fold(
  register_linear_gaussian_backend: None,
) -> None:
  """A whole-tree fitter's pairs must reach the next tree out of fold.

  Upstream prefers ``fit_level`` for a tree whose edges condition on
  nothing, and reads the next tree's inputs off the pairs it returns. Read
  in sample, they would leak each training row's response into the tree
  above; read out of fold, the fit must equal the default one.
  """
  structure = RVineStructure.from_order([2, 4, 1, 3])
  u = random_tensor((60, 4), low=0.05, high=0.95, seed=3)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  levels: list[int] = []

  def fit_level(
    tree: int, u_level: torch.Tensor, types: list[tuple[str, str]]
  ) -> list[RosenblattBicop]:
    levels.append(tree)
    return [
      RosenblattBicop().fit(u_e, controls)
      for u_e, _ in zip(u_level, types, strict=True)
    ]

  leveled = RosenblattVinecop(None, structure, device="cpu").fit(
    u, controls, fit_level=fit_level
  )
  default = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)

  assert levels == [0]
  _same_pairs(leveled, default)

  def foreign(
    tree: int, u_level: torch.Tensor, types: list[tuple[str, str]]
  ) -> list[BicopLike[torch.Tensor]]:
    del tree, u_level
    return [IndependenceBicop() for _ in types]

  with pytest.raises(TypeError, match="fit_edge of your own"):
    RosenblattVinecop(None, structure, device="cpu").fit(
      u, controls, fit_level=foreign
    )
