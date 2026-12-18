"""Analytic pair forecasts on the logit scale, with no external model."""

import torch

from npcc import NativeQuantiles, SequenceBackend, SequenceContext


class GaussianBackend(SequenceBackend):
  """Use known correlations in tree one and a root-dependent correlation later."""

  def __init__(self, batch_size: int = 32) -> None:
    super().__init__(batch_size=batch_size)
    self.calls: list[SequenceContext] = []

  def _predict(self, context: SequenceContext, horizon: int) -> NativeQuantiles:
    self.calls.append(context)
    query = context.queries
    assert query is not None
    z = torch.special.ndtri(query[..., 0].sigmoid())
    rho = torch.zeros_like(z)
    if query.shape[-1] > 1:
      rho = query[..., 1].sigmoid() - 0.5
    elif context.known_covariates is not None:
      rho = context.known_covariates[:, -horizon:, 0]
    t = torch.linspace(-3.5, 3.5, 501, dtype=z.dtype)
    cond = (rho * z)[..., None] + (1 - rho.square()).sqrt()[..., None] * t
    return NativeQuantiles(
      torch.logit(torch.special.ndtr(cond)), torch.special.ndtr(t)
    )


def gaussian_logpdf(
  a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
  """Evaluate an analytical log copula density at normal scores."""
  v = 1 - r.square()
  return -0.5 * (v.log() + (a - r * b).square() / v - a.square())
