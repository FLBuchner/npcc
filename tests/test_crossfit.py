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
from npcc.core.margin import MarginOptions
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
  transforms is fitted on data more uniform than any it meets. Every row is
  predicted exactly once, by a model fitted on the other folds, and the
  margin is refitted on every row afterwards, so its other methods answer
  as before.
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
  folds = fold_assignment(23, 4)
  torch.manual_seed(123)
  assert torch.equal(folds, fold_assignment(23, 4))
  counts = torch.bincount(folds, minlength=4)
  assert int(counts.max() - counts.min()) <= 1
  assert not torch.equal(folds, torch.arange(23) % 4)


def test_one_fold_reads_the_rows_in_sample() -> None:
  """``pit_folds=1`` is the in-sample transform, ``cdf(y, x=x)`` at the rows.

  It is the setting that reproduces a fit made before cross-fitting existed,
  so it must equal the plain evaluation exactly, not approximately.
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


def test_cross_fitted_transforms_differ_from_the_in_sample_ones() -> None:
  """With folds, a row's transform comes from a model that did not see it.

  The linear-Gaussian backend's residual scale shrinks onto its own
  responses, so in-sample transforms crowd towards the middle less than out
  of fold ones; equality would mean the folds were ignored. The margin's
  own ``cdf`` is unchanged by the cross-fit.
  """
  n = 30
  y = _responses(n, seed=3)
  x = torch.cat([_ids(n), _responses(n, seed=4).reshape(-1, 1)], dim=1)
  folded = LinearGaussianBackend(transform="identity", device="cpu").fit(y, x=x)
  in_sample = LinearGaussianBackend(
    transform="identity", device="cpu", pit_folds=1
  ).fit(y, x=x)
  before = folded.cdf(y, x=x)
  pits = folded.fitted_cdf()
  assert folded.pit_folds == 5
  assert not torch.allclose(pits, in_sample.fitted_cdf())
  # The refit on every row repeats the fit up to the least-squares solver's
  # rounding.
  torch.testing.assert_close(folded.cdf(y, x=x), before, rtol=0, atol=1e-12)
  assert pits is folded.fitted_cdf()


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
  to the class's ledger, so one fit's margins and pairs are checked
  together, whatever constructed them.
  """

  #: ``(instance id, rows predicted, rows predicted from themselves)``.
  ledger: list[tuple[int, int, int]] = []  # noqa: RUF012 - shared on purpose
  _context: set[tuple[float, ...]]

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    self._context = {tuple(row) for row in x.tolist()}
    super()._fit_model(x, z)

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    rows = [tuple(row) for row in x.tolist()]
    leaked = sum(row in self._context for row in rows)
    LeakSpy.ledger.append((id(self), len(rows), leaked))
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
