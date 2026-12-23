"""Equal-weight mixtures of conditional copulas, over orders or structures.

A chain-rule density depends on its variable order, and a vine on its
structure, though the copula they estimate does not. Rather than commit to one,
an equal-weight mixture averages ``K`` of them::

    c_bar(u | x) = (1 / K) sum_k c_k(u | x).

By the convexity of ``-log``, the mixture's Kullback--Leibler divergence from
the true copula is at most its members' average, and it gains most where they
disagree. :class:`RosenblattMixture` holds the members and evaluates the
mixture; it draws them itself when given only their number:

- **over orders**, ``min(K, d!)`` distinct orders drawn uniformly
  (:func:`~npcc.core.chaincop.draw_orders`), one
  :class:`~npcc.core.chaincop.RosenblattChaincop` each;
- **over structures**, the structure Dissmann's algorithm selects
  (:func:`~npcc.core.vinecop.select_structure`) and ``K - 1`` weighted random
  spanning-tree structures
  (:func:`~npcc.core.vinecop.weighted_random_structure`), one
  :class:`~npcc.core.vinecop.RosenblattVinecop` each.

Simulating from the mixture draws a member at random for each draw, so the
draws and the density, the members' mean, describe one distribution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Self, TypeAlias

import numpy as np
import torch
from pyvinecopulib.core import ConditioningContext, ControlsLike
from pyvinecopulib.core.extend import prepare_covariates

from npcc.core._forecast import restricted_rows
from npcc.core._placement import TensorPlacement
from npcc.core.chaincop import RosenblattChaincop, draw_orders
from npcc.core.vinecop import (
  RosenblattVinecop,
  select_structure,
  weighted_random_structure,
)

__all__ = ["RosenblattMixture", "mixture_log_density"]

#: A mixture member: either decomposition of the conditional copula.
MixtureMember: TypeAlias = RosenblattChaincop | RosenblattVinecop


def mixture_log_density(member_logs: torch.Tensor) -> torch.Tensor:
  """The log-density of the members' equal-weight mixture.

  Parameters
  ----------
  member_logs : torch.Tensor, shape (k, n)
      Each member's log-density at the same ``n`` points.

  Returns
  -------
  torch.Tensor, shape (n,)
      ``log((1 / k) * sum_j exp(member_logs[j]))``, computed without leaving
      log space, so members that underflow in density still count.
  """
  return torch.logsumexp(member_logs, dim=0) - math.log(member_logs.shape[0])


class RosenblattMixture(TensorPlacement):
  """Equal-weight mixture of chain-rule or vine copula densities.

  Built either from members, fitted or not, or from the number of members to
  draw. In the second case :meth:`fit` draws them from the data it is given
  the first time, and every later :meth:`fit` re-estimates the same members,
  as a vine's ``fit`` keeps its structure; to draw again, construct a new
  mixture.

  Parameters
  ----------
  members : sequence of RosenblattChaincop or RosenblattVinecop, or None
      The members, all of one dimension. ``None`` to draw them at the first
      :meth:`fit`, which then requires ``d``.
  d : int, or None, optional
      The number of variables, when the members are to be drawn.
  decomposition : {"vine", "chain"}, default="vine"
      Which decomposition the drawn members are: vines over structures, or
      chain-rule densities over orders.
  k : int, default=5
      How many members to draw. Over orders, at most ``d!`` are distinct, and
      ``min(k, d!)`` are drawn.
  seed : int, default=0
      Seed of the draws: member ``j`` (0-based) is drawn with the seed
      ``seed + j``, the first vine being the selected one, which needs none.
  context : ConditioningContext, or None, optional
      The drawn vines' conditioning context; ``None`` means non-simplified.
      Refused for chain-rule members, which condition on every earlier score
      by construction.
  device : str, torch.device, or None, optional
      Device of the drawn members. A fit moves them to the device their
      controls name, when they name one.

  Raises
  ------
  ValueError
      If neither ``members`` nor ``d`` is given, if both are and disagree, if
      the members differ in dimension, or if ``k`` is below 1.
  """

  supports_covariates: bool = True
  supports_weights: bool = False

  def __init__(
    self,
    members: Sequence[MixtureMember] | None = None,
    *,
    d: int | None = None,
    decomposition: Literal["vine", "chain"] = "vine",
    k: int = 5,
    seed: int = 0,
    context: ConditioningContext[torch.Tensor] | None = None,
    device: str | torch.device | None = None,
  ) -> None:
    if decomposition not in ("vine", "chain"):
      raise ValueError(
        f"decomposition must be 'vine' or 'chain'; got {decomposition!r}"
      )
    if type(k) is not int or k < 1:
      raise ValueError(f"k must be a positive integer; got {k!r}")
    if decomposition == "chain" and context is not None:
      raise ValueError(
        "context must be None for a mixture over orders: a chain-rule "
        "factor conditions on every earlier score by construction."
      )
    self.decomposition = decomposition
    self.k = k
    self.seed = seed
    self._context = context
    self._members: list[MixtureMember] = []
    if members is None:
      if d is None:
        raise ValueError(
          "RosenblattMixture needs its members, or d to draw them at fit."
        )
      if d < 2:
        raise ValueError(f"d must be at least 2; got {d}")
      self._d = d
      self._set_placement(device)
      return
    self._install(list(members), d)

  def _install(self, members: list[MixtureMember], d: int | None) -> None:
    """Adopt a list of members, checking their number and dimension."""
    if not members:
      raise ValueError("members must hold at least one copula.")
    dims = {member.dim for member in members}
    if len(dims) > 1:
      raise ValueError(f"members must share one dimension; got {sorted(dims)}")
    (dim,) = dims
    if d is not None and d != dim:
      raise ValueError(f"d is {d}, but the members have dimension {dim}.")
    self._d = dim
    self._members = members
    self._set_placement(members[0]._device)

  @property
  def members(self) -> list[MixtureMember]:
    """The members, in the order they were drawn or given."""
    return list(self._members)

  @property
  def d(self) -> int:
    """The number of variables."""
    return self._d

  @property
  def dim(self) -> int:
    """The number of variables, under pyvinecopulib's name."""
    return self._d

  @property
  def var_types(self) -> list[str]:
    """One ``"c"`` per variable: every member models continuous ones."""
    return ["c"] * self._d

  def _draw(self, u: torch.Tensor) -> list[MixtureMember]:
    """Draw the members from copula-scale data, as the class docstring says."""
    seeds = [self.seed + j for j in range(self.k)]
    if self.decomposition == "chain":
      return [
        RosenblattChaincop(order, device=self._device)
        for order in draw_orders(self._d, seeds)
      ]
    structures = [select_structure(u)] + [
      weighted_random_structure(u, s) for s in seeds[1:]
    ]
    return [
      RosenblattVinecop(
        None, structure, device=self._device, context=self._context
      )
      for structure in structures
    ]

  def fit(
    self,
    u: np.ndarray | torch.Tensor,
    /,
    controls: ControlsLike | None = None,
    *,
    x: torch.Tensor | None = None,
  ) -> Self:
    """Fit every member on the same data, drawing them first if needed.

    Parameters
    ----------
    u : array, shape (n, d), dtype float
        Copula-scale observations. Drawn structures and orders depend on them
        alone, pooled over any covariates.
    controls : ControlsLike, or None, optional
        The pair copulas' controls, handed to every member's ``fit``.
    x : array, shape (n, p), or None, optional
        Covariates every member conditions on.

    Returns
    -------
    RosenblattMixture
        ``self``, so the call chains.

    Raises
    ------
    ValueError
        If ``u`` does not have ``d`` columns.
    """
    u_t = self._prep(u)
    if u_t.ndim != 2 or u_t.shape[1] != self._d:
      raise ValueError(
        f"u must have shape (n, {self._d}); got {tuple(u_t.shape)}"
      )
    members = self._members or self._draw(u_t)
    for member in members:
      member.fit(u_t, controls, x=x)
    self._install(members, None)
    return self

  def _check_fitted(self) -> None:
    if not self._members:
      raise RuntimeError(
        "RosenblattMixture must be fitted before it is evaluated; call fit."
      )

  def member_logpdfs(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Each member's copula log-density at ``u``.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (k, n)
        Row ``j`` is member ``j``'s log-density.
    """
    self._check_fitted()
    return torch.stack([m.logpdf(u, x=x) for m in self._members])

  def fitted_logpdf(self) -> torch.Tensor:
    """The mixture's copula log-density at each fitted row, out of fold.

    :func:`mixture_log_density` of the members' own ``fitted_logpdf``, so
    every member's density is read off backends that did not have the row's
    responses in their context; for a chronological backend, the mixture's
    one-step-ahead log density. A member's own stays available through
    :attr:`members`.

    Returns
    -------
    torch.Tensor, shape (n,)
        One log density per fitted row; ``nan`` where any member has none.
    """
    self._check_fitted()
    return mixture_log_density(
      torch.stack([m.fitted_logpdf() for m in self._members])
    )

  def logpdf(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """The mixture's copula log-density, by :func:`mixture_log_density`.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n,)
        Log-density values.
    """
    return mixture_log_density(self.member_logpdfs(u, x=x))

  def pdf(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """The mixture's copula density, the members' mean.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape (n,)
        Density values.
    """
    self._check_fitted()
    return torch.stack([m.pdf(u, x=x) for m in self._members]).mean(dim=0)

  def loglik(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Total log-likelihood of the mixture at ``u``, ``nan`` rows left out.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per point.

    Returns
    -------
    torch.Tensor, shape ()
        The log-likelihood.
    """
    return torch.nansum(self.logpdf(u, x=x))

  def cdf(
    self,
    u: torch.Tensor,
    /,
    *,
    x: torch.Tensor | None = None,
    N: int = 10000,
    qrng: bool = True,
    seeds: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """The mixture's distribution function, the members' mean.

    Each member estimates its own by Monte Carlo, from ``N`` draws.

    Parameters
    ----------
    u : torch.Tensor, shape (m, d)
        Query points.
    x : None, optional
        Forwarded to every member, whose Monte-Carlo estimate refuses one.
    N : int, default=10000
        Number of Monte-Carlo draws per member.
    qrng : bool, default=True
        Draw them quasi-randomly.
    seeds : sequence of int, or None, optional
        Seeds of every member's draws.

    Returns
    -------
    torch.Tensor, shape (m,)
        Distribution values in ``[0, 1]``.
    """
    self._check_fitted()
    seed_list = None if seeds is None else list(seeds)
    return torch.stack(
      [m.cdf(u, x=x, N=N, qrng=qrng, seeds=seed_list) for m in self._members]
    ).mean(dim=0)

  def sample(
    self,
    n: int,
    *,
    x: torch.Tensor | None = None,
    qrng: bool = False,
    seeds: Sequence[int] | None = None,
  ) -> torch.Tensor:
    """Draw ``n`` points, each from a member drawn uniformly at random.

    Parameters
    ----------
    n : int
        The number of draws.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates, one row per draw; each member draws its own rows.
    qrng : bool, default=False
        Draw each member's base uniforms quasi-randomly; the choice of member
        is pseudo-random either way.
    seeds : sequence of int, or None, optional
        Seeds of the draw; the first seeds the choice of members, and each
        member's own draw is seeded from it. ``None`` for an unseeded draw.

    Returns
    -------
    torch.Tensor, shape (n, d)
        Copula-scale draws.
    """
    self._check_fitted()
    x_t = None if x is None else self._prep(x)
    # For the layout and row-alignment check and its message.
    prepare_covariates(self, x_t, n)
    generator = torch.Generator()
    if seeds:
      generator.manual_seed(int(seeds[0]))
    else:
      generator.seed()
    k = len(self._members)
    which = torch.randint(k, (n,), generator=generator)
    member_seeds = torch.randint(2**31 - 1, (k,), generator=generator)
    out = torch.empty((n, self._d), dtype=torch.float64, device=self._device)
    for j, member in enumerate(self._members):
      rows = (which == j).to(self._device)
      m = int(rows.sum())
      if m == 0:
        continue
      # Inside `forecast_at`, each draw forecasts its own row; the member
      # draws only some of them.
      with restricted_rows(rows):
        out[rows] = member.sample(
          m,
          x=None if x_t is None else x_t[rows],
          qrng=qrng,
          seeds=[int(member_seeds[j])] if seeds else None,
        )
    return out

  def rosenblatt(
    self, u: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Refuse: a mixture has no Rosenblatt transform of its members'.

    The mixture's own transform needs the mixture's conditional distributions
    along one order, which weigh each member by its density of the earlier
    variables -- a marginal density no vine member provides.

    Parameters
    ----------
    u : torch.Tensor, shape (n, d)
        Copula-scale points.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates.

    Returns
    -------
    torch.Tensor
        Never; this raises.

    Raises
    ------
    NotImplementedError
        Always. Use a member's ``rosenblatt``, or :meth:`sample`.
    """
    del u, x
    raise NotImplementedError(
      "RosenblattMixture has no Rosenblatt transform: it would weigh each "
      "member by a marginal density its vines do not provide. Use a "
      "member's rosenblatt, or sample from the mixture."
    )

  def inverse_rosenblatt(
    self, w: torch.Tensor, /, *, x: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Refuse, for the reason :meth:`rosenblatt` gives.

    Parameters
    ----------
    w : torch.Tensor, shape (n, d)
        Independent uniforms.
    x : torch.Tensor, shape (n, p), or None, optional
        Covariates.

    Returns
    -------
    torch.Tensor
        Never; this raises.

    Raises
    ------
    NotImplementedError
        Always. Use :meth:`sample` to draw from the mixture.
    """
    del w, x
    raise NotImplementedError(
      "RosenblattMixture has no inverse Rosenblatt transform; use sample to "
      "draw from the mixture, which picks a member per draw."
    )
