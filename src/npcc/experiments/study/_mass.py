"""The mass of an averaged vine, estimated from draws of its own sampler.

A vine of :class:`~npcc.core.RosenblattBicop` pairs averages each pair's two
Rosenblatt directions, so its density ``p`` is not normalized. Its sampler
draws from ``q``, the one-direction density of the same pairs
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

import numpy as np
import pandas as pd
import torch

from npcc.core import RosenblattVinecop, mixture_log_density

__all__ = ["importance_row", "sampler_mass", "truth_mass"]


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


def sampler_mass(
  members: Sequence[RosenblattVinecop],
  m: int,
  *,
  x: torch.Tensor | None = None,
  seed: int = 0,
) -> pd.DataFrame:
  """The averaged vine's mass, from ``m`` draws of its own sampler.

  Draw ``i`` is made at covariate row ``x[i]``, by a member chosen uniformly
  at random, from that member's sampler.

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
      One row per member, ``member`` its position as a string, then one
      with ``member = "mixture"``. Each holds ``mass``, ``mass_se``,
      ``log_mass`` and ``mass_ess_share`` of the averaged density's ratio
      ``p / q``, and ``control``, ``control_se``, ``log_control`` and
      ``control_ess_share`` of the alternate order's ``r / q``, whose mean
      is one.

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
    u = member.sample(int(rows.numel()), seeds=[seed + 1 + j], x=at)
    draws[rows.to(device)] = u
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
  p_k, q_k, r_k = (torch.stack(v) for v in (averaged, sampled, alternate))
  q = mixture_log_density(q_k)
  units: list[tuple[str, torch.Tensor, torch.Tensor]] = [
    (str(j), p_k[j], r_k[j]) for j in range(k)
  ]
  units.append(("mixture", mixture_log_density(p_k), mixture_log_density(r_k)))
  rows_out: list[dict[str, object]] = []
  for member, p, r in units:
    mass, control = importance_row(p - q), importance_row(r - q)
    rows_out.append(
      {
        "member": member,
        "draws": m,
        "mass": mass["mean"],
        "mass_se": mass["se"],
        "log_mass": mass["log_mean"],
        "mass_ess_share": mass["ess_share"],
        "control": control["mean"],
        "control_se": control["se"],
        "log_control": control["log_mean"],
        "control_ess_share": control["ess_share"],
      }
    )
  return pd.DataFrame(rows_out)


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
