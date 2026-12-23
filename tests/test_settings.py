"""Both decompositions, alone and mixed, in the unconditional and i.i.d. settings.

The unconditional setting has no ``Z`` and the i.i.d. one has regressors; the
copula half is a chain, a vine, or an equal-weight mixture of either. Every
combination must fit end to end through :class:`~npcc.core.RosenblattDist` and
answer the same evaluation surface.
"""

from __future__ import annotations

import pytest
import torch
from pyvinecopulib import RVineStructure

from npcc.core import (
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattChaincop,
  RosenblattDist,
  RosenblattMixture,
  RosenblattVinecop,
  create_backend,
)

COPULAS = ["chain", "vine", "chain-mixture", "vine-mixture"]


def _copula(
  kind: str,
) -> RosenblattChaincop | RosenblattVinecop | RosenblattMixture:
  match kind:
    case "chain":
      return RosenblattChaincop([2, 1, 3])
    case "vine":
      return RosenblattVinecop(None, RVineStructure.from_order([2, 1, 3]))
    case "chain-mixture":
      return RosenblattMixture(d=3, decomposition="chain", k=3)
    case _:
      return RosenblattMixture(d=3, decomposition="vine", k=3)


def _data(
  n: int, conditional: bool, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor | None]:
  gen = torch.Generator().manual_seed(seed)
  x = torch.randn(n, 2, generator=gen, dtype=torch.float64)
  z = torch.randn(n, 3, generator=gen, dtype=torch.float64)
  y = z + 0.8 * z[:, [0]]
  if not conditional:
    return y, None
  return y + x[:, [0]] - 0.5 * x[:, [1]], x


@pytest.mark.parametrize("conditional", [False, True], ids=["uncond", "iid"])
@pytest.mark.parametrize("kind", COPULAS)
def test_every_setting_fits_and_evaluates_every_decomposition(
  register_linear_gaussian_backend: None, kind: str, conditional: bool
) -> None:
  """A distribution fits and evaluates in each setting with each copula.

  Each pair is a separate route through the margin-to-copula step, the
  out-of-fold transforms and the copula's own covariate handling; one that
  dropped ``x``, or refused ``x=None``, would break one setting of one
  decomposition and pass the rest.
  """
  y, x = _data(120, conditional)
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )
  margins = [
    create_backend(
      "linear-gaussian",
      transform="identity",
      quantile_table_config=QuantileTableConfig(),
      eps=controls.eps,
      device="cpu",
      batch_size=controls.batch_size,
    )
    for _ in range(3)
  ]
  copula = _copula(kind)
  dist = RosenblattDist(copula, margins).fit(y, controls, x=x)
  test_y, test_x = _data(30, conditional, seed=1)

  logpdf = dist.logpdf(test_y, x=test_x)
  assert logpdf.shape == (30,)
  assert torch.isfinite(logpdf).all()
  torch.testing.assert_close(
    dist.loglik(test_y, x=test_x), logpdf.sum(), rtol=1e-12, atol=0
  )
  draws = dist.sample(30, x=test_x, seeds=[5])
  assert draws.shape == (30, 3)
  assert torch.isfinite(draws).all()
  if not isinstance(copula, RosenblattMixture):
    w = dist.rosenblatt(test_y, x=test_x)
    torch.testing.assert_close(
      dist.inverse_rosenblatt(w, x=test_x), test_y, rtol=1e-6, atol=1e-6
    )


def test_the_conditional_fit_reads_the_regressors(
  register_linear_gaussian_backend: None,
) -> None:
  """With regressors, the fitted distribution moves with them.

  The two settings differ only in ``Z``; a conditional fit that ignored it
  would score every row as the unconditional fit does.
  """
  y, x = _data(200, conditional=True)
  assert x is not None
  controls = FitControlsRosenblattVinecop(
    backend="linear-gaussian", transform="probit", device="cpu"
  )

  def fit(z: torch.Tensor | None) -> RosenblattDist:
    margins = [
      create_backend(
        "linear-gaussian",
        transform="identity",
        quantile_table_config=QuantileTableConfig(),
        eps=controls.eps,
        device="cpu",
        batch_size=controls.batch_size,
      )
      for _ in range(3)
    ]
    copula = RosenblattChaincop([1, 2, 3])
    return RosenblattDist(copula, margins).fit(y, controls, x=z)

  conditional = fit(x).loglik(y, x=x)
  unconditional = fit(None).loglik(y)
  assert float(conditional) > float(unconditional) + 50.0
