"""Out-of-fold pseudo-observations: the margin's, the pair's and the vine's."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Unpack, cast

import pytest
import torch
from pyvinecopulib import RVineStructure

from npcc.core import (
  ConditionalMargin,
  FitControlsRosenblattBicop,
  FitControlsRosenblattVinecop,
  RosenblattBicop,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattVinecop,
  registry,
)
from npcc.core._crossfit import fold_assignment
from npcc.core.margin import MarginOptions, QuantileTableConfig
from tests.conftest import LinearGaussianBackend, normal_quantiles


class ContextSpy(ConditionalMargin):
  """Records which rows each prediction was made from, and for which rows.

  The first feature column carries each row's identity, so a context and a
  query can be compared row by row. Its quantiles are those of
  ``Normal(0, 1)`` shifted by the context's mean response, so a value read
  off another context than the one asked for shows.
  """

  def __init__(self, **margin: Unpack[MarginOptions]) -> None:
    super().__init__(**margin)
    self.calls: list[tuple[set[int], set[int]]] = []
    self._context: set[int] = set()
    self._shift = torch.zeros((), dtype=torch.float64)

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    self._context = {int(v) for v in x[:, 0].tolist()}
    self._shift = z.mean()

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    self.calls.append(({int(v) for v in x[:, 0].tolist()}, set(self._context)))
    row = normal_quantiles(alphas) + self._shift
    return row.unsqueeze(0).expand(x.shape[0], -1).clone()


def _ids(n: int) -> torch.Tensor:
  """One feature column holding each row's index."""
  return torch.arange(n, dtype=torch.float64).reshape(-1, 1)


def _responses(n: int, seed: int = 0) -> torch.Tensor:
  gen = torch.Generator().manual_seed(seed)
  return torch.randn(n, generator=gen, dtype=torch.float64)


def test_iid_cross_fitting_never_puts_a_rows_response_in_its_own_context() -> (
  None
):
  """The i.i.d. ``fitted_cdf`` of row ``i`` never sees row ``i``'s response.

  A recording backend logs, for every prediction, the rows it predicts and
  the rows its context was fitted on; no predicted row may be among them.

  That is what the method is for: a backend that has a response in
  its context places it better than a new one, and a copula fitted on such
  transforms is fitted on data less dispersed than any it meets. Every row is
  predicted exactly once, by a model fitted on the other folds, and the
  margin's own model is still the one fitted on every row.
  """
  n = 23
  margin = ContextSpy(transform="identity", device="cpu", pit_folds=4)
  margin.fit(_responses(n), x=_ids(n))
  margin.calls.clear()

  pits = margin.fitted_cdf()

  assert pits.shape == (n,)
  predicted: set[int] = set()
  for queries, context in margin.calls:
    assert not queries & context
    assert not queries & predicted
    predicted |= queries
  assert predicted == set(range(n))
  assert len(margin.calls) == 4
  assert margin._context == set(range(n))


def test_the_folds_are_a_seeded_near_equal_partition() -> None:
  """The same rows always split the same way, into folds one row apart.

  A fold assignment that drew from the global generator would change the
  pseudo-observations -- and every copula fitted on them -- with whatever ran
  before; unequal folds would read some rows off much smaller contexts.
  """
  rows = torch.cat([_ids(23), _responses(23).reshape(-1, 1)], dim=1)
  folds = fold_assignment(rows, 4)
  torch.manual_seed(123)
  assert torch.equal(folds, fold_assignment(rows, 4))
  counts = torch.bincount(folds, minlength=4)
  assert int(counts.max() - counts.min()) <= 1
  assert not torch.equal(folds, torch.arange(23) % 4)
  # Without duplicates, row i is group i: reordering the columns' values
  # does not move a row to another fold.
  assert torch.equal(folds, fold_assignment(rows.flip(1), 4))


def test_identical_rows_share_a_fold() -> None:
  """An exact duplicate of a row is never in the context it is read from.

  Two rows equal in features and response are one observation for the
  backend: with the duplicate in another fold, row ``i``'s response is in
  the context ``i`` is predicted from, which is the leak cross-fitting
  exists to close. The folds are drawn over groups of identical rows, so
  their group counts still differ by at most one.
  """
  base = torch.cat([_ids(10), _responses(10).reshape(-1, 1)], dim=1)
  rows = torch.cat([base, base[:5], base[:2]])
  folds = fold_assignment(rows, 4)
  for i in range(rows.shape[0]):
    same = (rows == rows[i]).all(dim=1)
    assert bool((folds[same] == folds[i]).all())
  # The first ten rows are the ten groups, one each.
  groups = torch.bincount(folds[:10], minlength=4)
  assert int(groups.max() - groups.min()) <= 1

  n = rows.shape[0]
  margin = ContextSpy(transform="identity", device="cpu", pit_folds=4)
  margin.fit(rows[:, 1], x=rows[:, :1])
  margin.calls.clear()
  pits = margin.fitted_cdf()
  assert bool(pits.isfinite().all())
  predicted: set[int] = set()
  for queries, context in margin.calls:
    assert not queries & context
    predicted |= queries
  assert predicted == set(range(10))
  assert pits.shape == (n,)


@pytest.mark.parametrize(("n", "calls"), [(3, 3), (5, 5)])
def test_fewer_rows_than_folds_reads_each_row_off_the_others(
  n: int, calls: int
) -> None:
  """With ``n <= pit_folds`` rows, every row is its own fold.

  The documented fallback: a fold count above the number of rows would
  leave empty folds, whose model is fitted on every row and predicts none,
  or a partition that silently differs from the one documented. Every row
  is still predicted once, from the others alone.
  """
  margin = ContextSpy(transform="identity", device="cpu", pit_folds=5)
  margin.fit(_responses(n), x=_ids(n))
  margin.calls.clear()

  pits = margin.fitted_cdf()

  assert bool(pits.isfinite().all())
  assert len(margin.calls) == calls
  for queries, context in margin.calls:
    assert not queries & context
    assert context
  assert set().union(*(q for q, _ in margin.calls)) == set(range(n))


@pytest.mark.parametrize("n", [1, 4])
def test_one_distinct_row_has_no_out_of_fold_transform(n: int) -> None:
  """With one distinct row there is nothing to hold it out against: ``nan``.

  A single row, or rows that are all one row repeated, leave no context
  without the response being read; a number there would be an in-sample
  transform passed off as an out-of-fold one.
  """
  margin = ContextSpy(transform="identity", device="cpu", pit_folds=5)
  y = torch.full((n,), 0.3, dtype=torch.float64)
  margin.fit(y, x=torch.zeros(n, 1, dtype=torch.float64))
  margin.calls.clear()

  pits = margin.fitted_cdf()

  assert pits.shape == (n,)
  assert bool(pits.isnan().all())
  assert margin.calls == []


def test_one_fold_reads_the_rows_in_sample() -> None:
  """``pit_folds=1`` is the in-sample transform, ``cdf(y, x=x)`` at the rows.

  It is documented as exactly that evaluation, so a caller can read the
  in-sample transforms through it; anything approximate, or a fold model
  sneaking in, would make the two settings disagree.
  """
  n = 40
  y = _responses(n)
  margin = LinearGaussianBackend(
    transform="identity", device="cpu", pit_folds=1
  )
  x = torch.cat([_ids(n), y.reshape(-1, 1) ** 2], dim=1)
  margin.fit(y, x=x)
  torch.testing.assert_close(
    margin.fitted_cdf(), margin.cdf(y, x=x), rtol=0, atol=0
  )


def test_in_sample_transforms_are_less_dispersed_than_out_of_fold_ones() -> (
  None
):
  """In-sample transforms crowd towards 0.5; the out-of-fold ones do not.

  A flexible backend fitted on few rows fits its own responses closely, so
  read in sample they sit nearer the middle than a new response would --
  the bias cross-fitting exists to remove. Twelve noise features on forty
  rows make the linear-Gaussian backend that flexible, so the direction is
  not a matter of seed: transforms that ignored the folds would be as
  concentrated as the in-sample ones.
  """
  n = 40
  gen = torch.Generator().manual_seed(3)
  y = torch.randn(n, generator=gen, dtype=torch.float64)
  x = torch.randn(n, 12, generator=gen, dtype=torch.float64)
  folded = LinearGaussianBackend(transform="identity", device="cpu").fit(y, x=x)
  in_sample = LinearGaussianBackend(
    transform="identity", device="cpu", pit_folds=1
  ).fit(y, x=x)

  out_of_fold = folded.fitted_cdf().var()
  inside = in_sample.fitted_cdf().var()
  assert folded.pit_folds == 5
  assert float(inside) < float(out_of_fold)
  assert float(out_of_fold) > 1 / 12


def test_cross_fitting_leaves_the_fitted_model_alone() -> None:
  """Reading ``fitted_cdf`` does not refit, replace or move the margin's model.

  The fold models are fitted on copies. Refitting the margin itself and
  then refitting it once more on every row would cost a full fit per
  margin, and for a backend whose fit is not bit-reproducible -- TabICL on
  a GPU -- would leave a model that differs from the one ``fit`` returned,
  so every later evaluation would depend on whether the transforms had been
  read.
  """
  n = 30
  y = _responses(n, seed=3)
  x = torch.cat([_ids(n), _responses(n, seed=4).reshape(-1, 1)], dim=1)
  margin = LinearGaussianBackend(transform="identity", device="cpu").fit(y, x=x)
  beta, sd = margin._beta, margin._sd
  before = margin.cdf(y, x=x)

  margin.fitted_cdf()

  assert margin._beta is beta
  assert margin._sd is sd
  torch.testing.assert_close(margin.cdf(y, x=x), before, rtol=0, atol=0)


def test_the_cached_transforms_are_safe_to_edit_and_follow_the_settings() -> (
  None
):
  """The cached transforms are handed out as copies, and keyed on settings.

  A caller that edits the returned tensor in place must not change what the
  next call returns, and a change of ``pit_folds``, ``eps`` or the table
  configuration after a first call must not be answered with transforms
  computed under the old one.
  """
  n = 30
  y = _responses(n, seed=3)
  x = torch.cat([_ids(n), _responses(n, seed=4).reshape(-1, 1)], dim=1)
  margin = LinearGaussianBackend(transform="identity", device="cpu").fit(y, x=x)

  pits = margin.fitted_cdf()
  kept = pits.clone()
  pits.fill_(-1.0)
  torch.testing.assert_close(margin.fitted_cdf(), kept, rtol=0, atol=0)

  margin.pit_folds = 1
  torch.testing.assert_close(
    margin.fitted_cdf(), margin.cdf(y, x=x), rtol=0, atol=0
  )
  margin.pit_folds = 5
  # Recomputed, which repeats the folds' fits up to the solver's rounding.
  torch.testing.assert_close(margin.fitted_cdf(), kept, rtol=0, atol=1e-12)
  margin.quantile_table_config = QuantileTableConfig(n_quantiles=9)
  assert not torch.equal(margin.fitted_cdf(), kept)


def test_transforms_read_under_inference_mode_are_not_kept() -> None:
  """A first read under inference mode does not poison later ones.

  Tensors made under :func:`torch.inference_mode` refuse in-place updates
  and autograd outside it, so caching one would hand every later caller a
  tensor it cannot use the ordinary way.
  """
  margin = LinearGaussianBackend(transform="identity", device="cpu").fit(
    _responses(20), x=_ids(20)
  )
  with torch.inference_mode():
    inside = margin.fitted_cdf()
  outside = margin.fitted_cdf()
  assert not outside.is_inference()
  outside.add_(0.0)
  # Recomputed, which repeats the folds' fits up to the solver's rounding.
  torch.testing.assert_close(outside, inside.clone(), rtol=0, atol=1e-12)


def test_a_refit_recomputes_and_an_unfitted_margin_refuses() -> None:
  """The fitted transforms belong to the last fit, and to none before one.

  Returning a previous fit's transforms after a refit would fit a copula on
  another sample's pseudo-observations.
  """
  margin = LinearGaussianBackend(transform="identity", device="cpu")
  with pytest.raises(RuntimeError, match="not fitted"):
    margin.fitted_cdf()
  first = margin.fit(_responses(20), x=_ids(20)).fitted_cdf()
  second = margin.fit(_responses(25, seed=1), x=_ids(25)).fitted_cdf()
  assert first.shape == (20,)
  assert second.shape == (25,)


@pytest.mark.parametrize("pit_folds", [0, -1, 2.0, True])
def test_a_fold_count_must_be_a_positive_integer(pit_folds: object) -> None:
  """A zero, negative, float or boolean fold count is refused at construction.

  A boolean is an ``int`` and would read as one or no fold; a float would
  fail deep inside the partition with a message naming neither.
  """
  # Not an `int` on purpose, to reach the runtime check.
  bad = cast("int", pit_folds)
  with pytest.raises(ValueError, match="pit_folds must be a positive integer"):
    LinearGaussianBackend(pit_folds=bad)
  with pytest.raises(ValueError, match="pit_folds must be a positive integer"):
    FitControlsRosenblattBicop(pit_folds=bad)


def _copula_data(n: int, d: int, seed: int = 0) -> torch.Tensor:
  gen = torch.Generator().manual_seed(seed)
  z = torch.randn(n, d, generator=gen, dtype=torch.float64)
  z = z + 0.7 * z[:, [0]]
  return cast("torch.Tensor", torch.special.ndtr(z / z.std(dim=0)))


def test_the_pair_reads_its_h_functions_out_of_fold(
  register_linear_gaussian_backend: None,
) -> None:
  """``fitted_hfunc1/2`` are the matching direction's ``fitted_cdf``.

  ``hfunc1`` conditions on the first argument, so it is the V|U backend's;
  swapping them would hand a vine's next tree the other variable's
  pseudo-observations. With one fold they are the in-sample h-functions.
  """
  u = _copula_data(60, 2)
  controls = FitControlsRosenblattBicop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  pair = RosenblattBicop(controls).fit(u)
  eps = controls.eps
  torch.testing.assert_close(
    pair.fitted_hfunc1(),
    pair.v_given_ux_.fitted_cdf().clamp(eps, 1 - eps),
    rtol=0,
    atol=0,
  )
  torch.testing.assert_close(
    pair.fitted_hfunc2(),
    pair.u_given_vx_.fitted_cdf().clamp(eps, 1 - eps),
    rtol=0,
    atol=0,
  )
  assert pair.v_given_ux_.pit_folds == 5

  in_sample = RosenblattBicop(
    FitControlsRosenblattBicop(
      backend="linear-gaussian",
      transform="probit",
      device="cpu",
      pit_folds=1,
    )
  ).fit(u)
  torch.testing.assert_close(
    in_sample.fitted_hfunc1(), in_sample.hfunc1(u), rtol=0, atol=1e-12
  )
  torch.testing.assert_close(
    in_sample.fitted_hfunc2(), in_sample.hfunc2(u), rtol=0, atol=1e-12
  )


@pytest.mark.parametrize("pit_folds", [1, 5])
def test_the_vine_fits_its_second_tree_on_out_of_fold_h_functions(
  register_linear_gaussian_backend: None,
  monkeypatch: pytest.MonkeyPatch,
  pit_folds: int,
) -> None:
  """Tree 2's pseudo-observations are tree 1's out-of-fold h-functions.

  On the D-vine 1-2-3, edge (1, 3 | 2) is fitted on ``h(u1 | u2)`` and
  ``h(u3 | u2)``. They must be the first tree's ``fitted_hfunc`` values --
  out of fold, so no later tree is fitted on transforms a backend computed
  with the response in its context -- and with one fold the in-sample
  h-functions, so that setting reproduces the plain cascade.
  """
  fitted: list[torch.Tensor] = []
  original = RosenblattBicop.fit

  def record(
    self: RosenblattBicop, u: torch.Tensor, /, *args: Any, **kwargs: Any
  ) -> RosenblattBicop:
    fitted.append(torch.as_tensor(u).clone())
    return original(self, u, *args, **kwargs)

  monkeypatch.setattr(RosenblattBicop, "fit", record)
  u = _copula_data(80, 3, seed=2)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian",
    transform="probit",
    device="cpu",
    pit_folds=pit_folds,
  )
  structure = RVineStructure.from_order([1, 2, 3])
  vine = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)

  assert all(
    isinstance(p, RosenblattBicop) for row in vine.pair_copulas for p in row
  )
  assert len(fitted) == 3
  tree2 = fitted[2]
  firsts = vine.pair_copulas[0]
  candidates = [
    h for pair in firsts for h in (pair.fitted_hfunc1(), pair.fitted_hfunc2())
  ]
  for col in range(2):
    assert any(
      torch.allclose(tree2[:, col], h, rtol=0, atol=1e-12) for h in candidates
    )
  if pit_folds == 1:
    in_sample = [
      h
      for pair in firsts
      for cols in ([0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0])
      for h in (pair.hfunc1(u[:, cols]), pair.hfunc2(u[:, cols]))
    ]
    for col in range(2):
      assert any(
        torch.allclose(tree2[:, col], h, rtol=0, atol=1e-12) for h in in_sample
      )


class LeakSpy(LinearGaussianBackend):
  """The linear-Gaussian backend, recording any row predicted from itself.

  A row is told by its feature vector, continuous and so distinct per row:
  a prediction whose query row is among the rows the model was last fitted
  on read that row's response off its own context. Every instance appends
  to the class's ledger under the margin it belongs to, so one fit's
  margins and pairs are checked together, whatever constructed them.
  """

  #: ``(owner, rows predicted, rows predicted from themselves)``.
  ledger: list[tuple[int, int, int]] = []  # noqa: RUF012 - shared on purpose
  _context: set[tuple[float, ...]]

  def __init__(self, **margin: Unpack[MarginOptions]) -> None:
    super().__init__(**margin)
    # The fold models are copies of the margin, and their predictions count
    # as the margin's own.
    self.owner = id(self)

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    self._context = {tuple(row) for row in x.tolist()}
    super()._fit_model(x, z)

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    rows = [tuple(row) for row in x.tolist()]
    leaked = sum(row in self._context for row in rows)
    LeakSpy.ledger.append((self.owner, len(rows), leaked))
    return super()._predict_quantiles(x, alphas)


@pytest.fixture
def leak_spy() -> Iterator[list[tuple[int, int, int]]]:
  """Register :class:`LeakSpy` as ``"leak-spy"``; yield its cleared ledger."""

  def factory(**kwargs: object) -> LeakSpy:
    margin = {
      k: v for k, v in kwargs.items() if k in MarginOptions.__annotations__
    }
    return LeakSpy(**cast("MarginOptions", margin))

  LeakSpy.ledger = []
  registry.register_backend("leak-spy", factory)
  try:
    yield LeakSpy.ledger
  finally:
    registry._REGISTRY.pop("leak-spy", None)


def _leak_controls() -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend="leak-spy", transform="probit", device="cpu"
  )


def test_the_default_vine_fit_reads_no_edge_off_its_own_rows(
  leak_spy: list[tuple[int, int, int]],
) -> None:
  """A plain ``RosenblattVinecop.fit`` never predicts a row from itself.

  Nothing is asked of the caller: on the default path every edge's
  h-functions handed to the next tree are out of fold, so no backend at any
  edge of any tree is queried at a row its context holds. Each tree-1 pair
  must have predicted every row in the direction tree 2 reads, or the check
  is empty.
  """
  u = _copula_data(60, 3, seed=5)
  structure = RVineStructure.from_order([1, 2, 3])
  vine = RosenblattVinecop(None, structure).fit(u, _leak_controls())

  assert leak_spy
  assert all(leaked == 0 for _, _, leaked in leak_spy)
  predicted: dict[int, int] = {}
  for owner, rows, _ in leak_spy:
    predicted[owner] = predicted.get(owner, 0) + rows
  for pair in vine.pair_copulas[0]:
    assert isinstance(pair, RosenblattBicop)
    directions = (pair.v_given_ux_, pair.u_given_vx_)
    assert any(predicted.get(id(margin)) == 60 for margin in directions)


@pytest.mark.parametrize("decomposition", ["vine", "chain"])
def test_the_default_distribution_fit_reads_no_row_off_itself(
  leak_spy: list[tuple[int, int, int]], decomposition: str
) -> None:
  """A plain ``RosenblattDist.fit`` never predicts a row from itself.

  The margins' transforms are out of fold, and so is every vine edge's;
  the chain needs none beyond the margins'. With regressors, each margin's
  rows are told apart by them, so the check reaches the margins too.
  """
  gen = torch.Generator().manual_seed(6)
  x = torch.randn(50, 2, generator=gen, dtype=torch.float64)
  z = torch.randn(50, 3, generator=gen, dtype=torch.float64)
  y = z + 0.7 * z[:, [0]] + x[:, [0]]
  copula = (
    RosenblattVinecop(None, RVineStructure.from_order([1, 2, 3]))
    if decomposition == "vine"
    else RosenblattChaincop([2, 3, 1])
  )
  margins = [LeakSpy(transform="identity", device="cpu") for _ in range(3)]
  RosenblattDist(copula, margins).fit(y, _leak_controls(), x=x)

  assert all(leaked == 0 for _, _, leaked in leak_spy)
  predicted: dict[int, int] = {}
  for owner, rows, _ in leak_spy:
    predicted[owner] = predicted.get(owner, 0) + rows
  for margin in margins:
    assert predicted.get(id(margin)) == 50
