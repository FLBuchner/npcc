"""Equal-weight mixtures of chain-rule and vine copulas."""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import pytest
import torch
from pyvinecopulib import RVineStructure
from pyvinecopulib.core import SimplifiedContext

from npcc.core import (
  FitControlsRosenblattVinecop,
  RosenblattChaincop,
  RosenblattMixture,
  RosenblattVinecop,
  draw_orders,
  mixture_log_density,
  select_structure,
  weighted_random_structure,
)
from npcc.core.mixture import _structure_key


def _controls() -> FitControlsRosenblattVinecop:
  return FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )


def _sample(
  n: int, d: int = 3, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
  """Dependent copula data whose dependence moves with ``x``, and ``x``."""
  gen = torch.Generator().manual_seed(seed)
  x = torch.rand(n, 1, generator=gen, dtype=torch.float64)
  z = torch.randn(n, d, generator=gen, dtype=torch.float64)
  z = z + 0.8 * z[:, [0]] + (x - 0.5)
  return cast("torch.Tensor", torch.special.ndtr(z / z.std(dim=0))), x


def _fitted_chains(u: torch.Tensor, x: torch.Tensor) -> RosenblattMixture:
  members = [RosenblattChaincop([1, 2, 3]), RosenblattChaincop([3, 1, 2])]
  return RosenblattMixture(members).fit(u, _controls(), x=x)


def test_the_density_is_the_members_mean(
  register_linear_gaussian_backend: None,
) -> None:
  """The mixture's density is the plain mean of its members' densities.

  Equal weights are the estimator: a mean over log-densities instead -- a
  geometric mixture -- is not a density at all, and a weighted mean is
  another estimator. ``logpdf`` must be the same number in log space, and
  ``loglik`` its sum.
  """
  u, x = _sample(200)
  mixture = _fitted_chains(u, x)
  test_u, test_x = _sample(50, seed=1)

  members = torch.stack([m.pdf(test_u, x=test_x) for m in mixture.members])
  torch.testing.assert_close(
    mixture.pdf(test_u, x=test_x), members.mean(dim=0), rtol=0, atol=0
  )
  torch.testing.assert_close(
    mixture.logpdf(test_u, x=test_x),
    members.mean(dim=0).log(),
    rtol=1e-12,
    atol=1e-12,
  )
  torch.testing.assert_close(
    mixture.loglik(test_u, x=test_x),
    mixture.logpdf(test_u, x=test_x).sum(),
    rtol=1e-12,
    atol=0,
  )
  assert not torch.allclose(members[0], members[1])


def test_the_log_density_survives_members_that_underflow() -> None:
  """A member whose density underflows still counts, in log space.

  Exponentiating ``-800`` gives zero in ``float64``, so the log of a mean of
  densities would be ``-inf``; the logsumexp form keeps the true value.
  """
  logs = torch.tensor([[-800.0], [-801.0]], dtype=torch.float64)
  expected = -800.0 + math.log((1.0 + math.exp(-1.0)) / 2.0)
  torch.testing.assert_close(
    mixture_log_density(logs),
    torch.tensor([expected], dtype=torch.float64),
    rtol=1e-12,
    atol=0,
  )


def _marked(
  mixture: RosenblattMixture, monkeypatch: pytest.MonkeyPatch
) -> list[torch.Tensor | None]:
  """Make member ``j`` draw rows of the constant ``j + 1``.

  Returns the list each member's received covariates are appended to.
  """
  received: list[torch.Tensor | None] = []
  for j, member in enumerate(mixture.members):

    def sample(
      m: int,
      *,
      x: torch.Tensor | None = None,
      qrng: bool = False,
      seeds: list[int] | None = None,
      mark: float = float(j + 1),
    ) -> torch.Tensor:
      del qrng, seeds
      received.append(x)
      return torch.full((m, 3), mark, dtype=torch.float64)

    monkeypatch.setattr(member, "sample", sample)
  return received


def test_each_draw_comes_from_one_member_drawn_at_random(
  register_linear_gaussian_backend: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Every draw is a whole draw of one member, the members chosen uniformly.

  Mixing columns of different members' draws, or drawing always from the
  first, would sample another distribution than the density describes. With
  covariates, each member is handed exactly the rows it draws for.
  """
  u, x = _sample(200)
  mixture = _fitted_chains(u, x)
  received = _marked(mixture, monkeypatch)
  n = 2000
  query = torch.arange(n, dtype=torch.float64).reshape(-1, 1)

  draws = mixture.sample(n, x=query, seeds=[7])

  rows = draws[:, 0]
  assert torch.equal(draws, rows.unsqueeze(1).expand(-1, 3))
  assert set(rows.tolist()) == {1.0, 2.0}
  share = float((rows == 1.0).double().mean())
  assert 0.45 < share < 0.55
  assert len(received) == 2
  for j, got in enumerate(received):
    assert got is not None
    assert torch.equal(got, query[rows == float(j + 1)])
  torch.testing.assert_close(
    mixture.sample(n, x=query, seeds=[7]), draws, rtol=0, atol=0
  )


@pytest.mark.parametrize("k", [3, 10])
def test_orders_are_drawn_from_the_seed_and_kept_on_refit(
  register_linear_gaussian_backend: None, k: int
) -> None:
  """A mixture over orders draws ``draw_orders(d, seed, ..., seed + k - 1)``.

  At most ``d!`` orders are distinct, so asking for more draws them all
  rather than repeating one. A refit re-estimates the same members rather
  than drawing new ones, as a vine's ``fit`` keeps its structure.
  """
  u, x = _sample(150)
  mixture = RosenblattMixture(d=3, decomposition="chain", k=k, seed=4)
  mixture.fit(u, _controls(), x=x)

  expected = draw_orders(3, [4 + j for j in range(k)])
  assert [m.order for m in mixture.members] == expected
  assert len(expected) == min(k, 6)
  first = mixture.members
  mixture.fit(_sample(150, seed=2)[0], _controls(), x=x)
  assert all(a is b for a, b in zip(first, mixture.members, strict=True))


def _structures(mixture: RosenblattMixture) -> list[RVineStructure]:
  return [cast("RosenblattVinecop", m).structure for m in mixture.members]


def test_structures_are_the_selected_one_and_weighted_random_ones(
  register_linear_gaussian_backend: None,
) -> None:
  """A mixture over structures starts from the one Dissmann selects.

  The rest are weighted random spanning trees seeded ``seed + 1``, ``seed +
  2``, ..., in seed order, a draw repeating a structure already held skipped
  -- members all on one structure would make the mixture a single vine at
  ``k`` times the cost.
  """
  u, _ = _sample(150)
  mixture = RosenblattMixture(d=3, k=3, seed=10).fit(u, _controls())

  expected = [select_structure(u)]
  for seed in range(11, 51):
    drawn = weighted_random_structure(u, seed)
    if all(_structure_key(drawn) != _structure_key(s) for s in expected):
      expected.append(drawn)
  assert _structures(mixture) == expected[:3]
  assert all(isinstance(m, RosenblattVinecop) for m in mixture.members)


@pytest.mark.parametrize(("d", "expected"), [(3, 3), (5, 5)])
def test_drawn_structures_are_distinct(
  register_linear_gaussian_backend: None, d: int, expected: int
) -> None:
  """No two members of a mixture over structures are the same vine.

  A structure drawn twice weighs twice in an equal-weight mixture, so the
  mixture would be another estimator than the one documented, at the cost
  of a redundant member. At ``d = 3`` there are only three vines, and five
  draws repeated some of them; asking for five then gives the three.
  """
  u, _ = _sample(150, d=d)
  mixture = RosenblattMixture(d=d, k=5).fit(u, _controls())

  keys = {_structure_key(s) for s in _structures(mixture)}
  assert len(mixture.members) == expected
  assert len(keys) == expected


def test_a_vine_and_its_reversal_are_one_structure() -> None:
  """Structures are compared as vines, not as the arrays that store them.

  The D-vines 1-2-3 and 3-2-1 have different R-vine arrays and the same
  edges, so comparing arrays would keep both as distinct members.
  """
  forward = RVineStructure.from_order([1, 2, 3])
  backward = RVineStructure.from_order([3, 2, 1])
  other = RVineStructure.from_order([2, 1, 3])
  assert forward != backward
  assert _structure_key(forward) == _structure_key(backward)
  assert _structure_key(forward) != _structure_key(other)


def test_the_distribution_function_is_the_members_mean(
  register_linear_gaussian_backend: None,
) -> None:
  """The mixture's ``cdf`` is the plain mean of its members' ``cdf``.

  Equal weights make the mixture's distribution function the members'
  average, each estimated by Monte Carlo from the same seeds; reading one
  member's, or dropping the seeds on the way, would answer for another
  distribution or not repeat.
  """
  u, _ = _sample(200)
  members = [RosenblattChaincop([1, 2, 3]), RosenblattChaincop([3, 1, 2])]
  mixture = RosenblattMixture(members).fit(u, _controls())
  query = torch.tensor(
    [[0.3, 0.4, 0.5], [0.7, 0.6, 0.8], [0.9, 0.9, 0.9]], dtype=torch.float64
  )

  value = mixture.cdf(query, N=400, seeds=[3])
  each = torch.stack([m.cdf(query, N=400, seeds=[3]) for m in members])
  torch.testing.assert_close(value, each.mean(dim=0), rtol=0, atol=0)
  torch.testing.assert_close(
    mixture.cdf(query, N=400, seeds=[3]), value, rtol=0, atol=0
  )
  assert bool(((value >= 0) & (value <= 1)).all())
  assert float(value[0]) < float(value[1]) < float(value[2])


def test_a_mixture_has_no_rosenblatt_transform(
  register_linear_gaussian_backend: None,
) -> None:
  """The transforms are refused rather than read off one member.

  A member's transform is not the mixture's, and a draw through it would
  sample that member alone while claiming to sample the mixture.
  """
  u, x = _sample(100)
  mixture = _fitted_chains(u, x)
  with pytest.raises(NotImplementedError, match="no Rosenblatt transform"):
    mixture.rosenblatt(u, x=x)
  with pytest.raises(NotImplementedError, match="no inverse Rosenblatt"):
    mixture.inverse_rosenblatt(u, x=x)


def test_an_unfitted_mixture_refuses_to_evaluate() -> None:
  """A mixture with no members yet says so, instead of averaging nothing.

  The mean of an empty stack is ``nan``, which would pass as a density.
  """
  mixture = RosenblattMixture(d=3)
  u, _ = _sample(5)
  with pytest.raises(RuntimeError, match="must be fitted"):
    mixture.pdf(u)
  with pytest.raises(RuntimeError, match="must be fitted"):
    mixture.sample(5)


def test_the_constructor_refuses_what_it_cannot_draw_or_hold() -> None:
  """Inconsistent construction arguments fail at construction.

  Each would otherwise fail at the first fit with a message naming neither
  the argument nor the fix, or -- for a chain given a context -- be dropped.
  """
  with pytest.raises(ValueError, match="'vine' or 'chain'"):
    # Not a decomposition on purpose, to reach the runtime check.
    RosenblattMixture(d=3, decomposition=cast("Literal['vine']", "tree"))
  with pytest.raises(ValueError, match="k must be a positive integer"):
    RosenblattMixture(d=3, k=0)
  with pytest.raises(ValueError, match="context must be None"):
    RosenblattMixture(d=3, decomposition="chain", context=SimplifiedContext())
  with pytest.raises(ValueError, match="must be given its members, or d"):
    RosenblattMixture()
  with pytest.raises(ValueError, match="d must be at least 2"):
    RosenblattMixture(d=1)
  with pytest.raises(ValueError, match="share one dimension"):
    RosenblattMixture(
      [RosenblattChaincop([1, 2]), RosenblattChaincop([1, 2, 3])]
    )
  with pytest.raises(ValueError, match="d must equal the members' dimension"):
    RosenblattMixture([RosenblattChaincop([1, 2, 3])], d=4)
  with pytest.raises(ValueError, match="members must hold at least one"):
    RosenblattMixture([])
  vine = RosenblattVinecop(None, RVineStructure.from_order([1, 2, 3]))
  assert RosenblattMixture([vine]).dim == 3


@pytest.mark.parametrize(
  ("setting", "value"),
  [
    ("k", 3),
    ("seed", 7),
    ("decomposition", "chain"),
    ("context", SimplifiedContext()),
    ("device", "cpu"),
  ],
)
def test_given_members_refuse_the_settings_of_drawn_ones(
  setting: str, value: object
) -> None:
  """A drawing setting passed beside given members is refused, not dropped.

  ``k``, ``seed``, ``decomposition``, ``context`` and ``device`` configure
  the members drawn at fit; given members are used as they are, so a caller
  asking for three of them, or for a simplified context, would get neither
  and not know it.
  """
  vine = RosenblattVinecop(None, RVineStructure.from_order([1, 2, 3]))
  kwargs = cast("dict[str, Any]", {setting: value})
  with pytest.raises(ValueError, match=f"{setting} must be left at its"):
    RosenblattMixture([vine], **kwargs)
