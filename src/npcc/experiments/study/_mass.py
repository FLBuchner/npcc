"""The mass of an averaged vine, estimated from draws of its own sampler.

The averaged vine multiplies its :class:`~npcc.core.RosenblattBicop` pairs'
densities, each the average of two Rosenblatt directions
(:meth:`~npcc.core.RosenblattVinecop.pair_average_logpdf`), so ``p`` is not
normalized. Its sampler, along the structure's one order
(:meth:`~npcc.core.RosenblattVinecop.sample_along_order`), draws from ``q``,
the one-direction density of the same pairs
(:meth:`~npcc.core.RosenblattVinecop.logpdf_by_direction`), which is. The
mean of ``p / q`` over draws from ``q`` therefore estimates the mass of
``p``, by importance sampling with the sampler as proposal, at any ``d``.

**Control.** The same pairs read in another valid order
(:meth:`~npcc.core.RosenblattVinecop.alternate_removal`) give a second
normalized density ``r``, so the mean of ``r / q`` over the same draws must
be one. It needs no evaluation of its own, only the other direction on the
edges where the two orders differ, and a mean far from one says the draws
are not ``q``'s or the densities not what they claim.

**Mixtures.** For members ``1..K``, the draws come from the mixture of their
samplers, ``q = mean_k q_k``, and every member is evaluated at every draw.
The mixture's mass is the mean of ``mean_k p_k / q``, and member ``k``'s the
mean of ``p_k / q``; each control is the mean of the matching ``r / q``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from npcc.core import RosenblattVinecop, mixture_log_density

__all__ = [
  "SamplerDraws",
  "importance_row",
  "mass_rows",
  "sampler_draws",
  "sampler_mass",
  "truth_mass",
]


def importance_row(log_ratio: torch.Tensor) -> dict[str, float]:
  """The mean of importance ratios given on the log scale, with its spread.

  Parameters
  ----------
  log_ratio : torch.Tensor, shape (m,)
      ``log w`` at each of ``m`` draws.

  Returns
  -------
  dict of str to float
      ``mean``, the mean of ``w``; ``se``, its standard error;
      ``log_mean``, the log of ``mean``; and ``ess_share``,
      ``(sum w)^2 / (m sum w^2)``.
  """
  m = int(log_ratio.shape[0])
  # Scaled by the largest ratio, so a ratio past exp(709) still counts.
  top = float(log_ratio.max())
  w = torch.exp(log_ratio - top)
  mean = float(w.mean())
  sd = float(w.std(correction=1)) if m > 1 else float("nan")
  ess = float(w.sum() ** 2 / (m * (w * w).sum()))
  scale = math.exp(top) if top < 709.0 else float("inf")
  return {
    "mean": mean * scale,
    "se": sd * scale / math.sqrt(m),
    "log_mean": math.log(mean) + top,
    "ess_share": ess,
  }


class SamplerDraws(NamedTuple):
  """Draws of a mixture's sampler and every member's log densities there.

  Attributes
  ----------
  u : torch.Tensor, shape (m, d)
      The draws, on the CPU.
  chosen : torch.Tensor, shape (m,)
      The member each was drawn from.
  averaged : torch.Tensor, shape (k, m)
      Each member's averaged log density ``log p_k``.
  sampled : torch.Tensor, shape (k, m)
      Each member's one-direction log density ``log q_k``, in its sampler's
      order.
  alternate : torch.Tensor, shape (k, m)
      Each member's one-direction log density ``log r_k``, in the alternate
      order.
  """

  u: torch.Tensor
  chosen: torch.Tensor
  averaged: torch.Tensor
  sampled: torch.Tensor
  alternate: torch.Tensor


def sampler_draws(
  members: Sequence[RosenblattVinecop],
  m: int,
  *,
  x: torch.Tensor | None = None,
  seed: int = 0,
) -> SamplerDraws:
  """Draw ``m`` times from the members' mixture and evaluate every member.

  Draw ``i`` is made at covariate row ``x[i]``, by a member chosen uniformly
  at random, along that member's own order.

  Parameters
  ----------
  members : sequence of RosenblattVinecop
      The fitted members of a mixture, or one vine.
  m : int
      The number of draws.
  x : torch.Tensor, shape (m, p), or None, optional
      One covariate row per draw; ``None`` for an unconditional vine.
  seed : int, default=0
      Seeds the members chosen and every draw.

  Returns
  -------
  SamplerDraws
      The draws and the three log densities of every member at each.

  Raises
  ------
  ValueError
      If there is no member, or ``x`` does not hold ``m`` rows.
  """
  if not members:
    raise ValueError("sampler_mass must be given at least one member; got 0")
  if x is not None and int(x.shape[0]) != m:
    raise ValueError(
      f"sampler_mass must be given one covariate row per draw; got "
      f"{int(x.shape[0])} rows for {m} draws"
    )
  k = len(members)
  generator = torch.Generator().manual_seed(seed)
  chosen = torch.randint(k, (m,), generator=generator)
  device = members[0]._device
  draws = torch.empty(m, members[0].d, dtype=torch.float64, device=device)
  for j, member in enumerate(members):
    rows = torch.nonzero(chosen == j).flatten()
    if rows.numel() == 0:
      continue
    at = None if x is None else x[rows].to(device)
    draws[rows.to(device)] = member.sample_along_order(
      int(rows.numel()), seeds=[seed + 1 + j], x=at
    )
  averaged, sampled, alternate = [], [], []
  x_all = None if x is None else x.to(device)
  for member in members:
    p, v_given_u, u_given_v = member.logpdf_by_direction(draws, x=x_all)
    other = member.peeling_directions(member.alternate_removal())
    other = other.to(device)[:, None]
    averaged.append(p.detach().cpu())
    sampled.append(u_given_v.sum(dim=0).detach().cpu())
    alternate.append(
      torch.where(other, u_given_v, v_given_u).sum(dim=0).detach().cpu()
    )
  return SamplerDraws(
    u=draws.detach().cpu(),
    chosen=chosen,
    averaged=torch.stack(averaged),
    sampled=torch.stack(sampled),
    alternate=torch.stack(alternate),
  )


def mass_rows(drawn: SamplerDraws) -> pd.DataFrame:
  """Each member's and the mixture's mass and control, from their draws.

  Parameters
  ----------
  drawn : SamplerDraws
      From :func:`sampler_draws`.

  Returns
  -------
  pandas.DataFrame
      One row per member, ``member`` its position as a string, then one
      with ``member = "mixture"``. Each holds ``mass``, ``mass_se``,
      ``log_mass``, ``log_mass_se`` (the delta method's) and
      ``mass_ess_share`` of the averaged density's ratio ``p / q``, and the
      same, named ``control``, of the alternate order's ``r / q``, whose
      mean is one.
  """
  p_k, q_k, r_k = drawn.averaged, drawn.sampled, drawn.alternate
  k, m = int(p_k.shape[0]), int(p_k.shape[1])
  q = mixture_log_density(q_k)
  units: list[tuple[str, torch.Tensor, torch.Tensor]] = [
    (str(j), p_k[j], r_k[j]) for j in range(k)
  ]
  units.append(("mixture", mixture_log_density(p_k), mixture_log_density(r_k)))
  rows_out: list[dict[str, object]] = []
  for member, p, r in units:
    row: dict[str, object] = {"member": member, "draws": m}
    for name, log_ratio in (("mass", p - q), ("control", r - q)):
      est = importance_row(log_ratio)
      row[name] = est["mean"]
      row[f"{name}_se"] = est["se"]
      row[f"log_{name}"] = est["log_mean"]
      row[f"log_{name}_se"] = est["se"] / est["mean"]
      row[f"{name}_ess_share"] = est["ess_share"]
    rows_out.append(row)
  return pd.DataFrame(rows_out)


def sampler_mass(
  members: Sequence[RosenblattVinecop],
  m: int,
  *,
  x: torch.Tensor | None = None,
  seed: int = 0,
) -> pd.DataFrame:
  """The averaged vine's mass, from ``m`` draws of its own sampler.

  :func:`sampler_draws`, then :func:`mass_rows`.

  Parameters
  ----------
  members : sequence of RosenblattVinecop
      The fitted members of a mixture, or one vine.
  m : int
      The number of draws.
  x : torch.Tensor, shape (m, p), or None, optional
      One covariate row per draw; ``None`` for an unconditional vine.
  seed : int, default=0
      Seeds the members chosen and every draw.

  Returns
  -------
  pandas.DataFrame
      As :func:`mass_rows`.
  """
  return mass_rows(sampler_draws(members, m, x=x, seed=seed))


def truth_mass(log_ratio: np.ndarray | torch.Tensor) -> dict[str, float]:
  """A copula's mass from its log ratios to the truth at the truth's draws.

  The test points' true transforms are draws from the true copula, so the
  mean of ``c_hat / c`` over them estimates the mass of ``c_hat``, as the
  study's summaries estimate it.

  Parameters
  ----------
  log_ratio : array, shape (m,)
      ``log c_hat - log c`` at each test point.

  Returns
  -------
  dict of str to float
      As :func:`importance_row`.
  """
  return importance_row(torch.as_tensor(log_ratio, dtype=torch.float64))
