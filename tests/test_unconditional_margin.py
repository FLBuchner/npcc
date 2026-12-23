"""Tests for unconditional margins on backends that need a varying feature.

TabPFN, TabICL and Nori drop a feature that is constant across the fit rows
and cannot be fitted on none, so a margin fitted without ``x`` is fitted on
the auxiliary feature ``noise_feature_seed`` draws. The fake here refuses
constant features as they do, and its answers depend on the feature it was
fitted on, so a fit on a constant column, or on a feature drawn differently,
shows.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from npcc import QuantileTableConfig, TabPFNQuantileBackend, create_backend
from npcc.core import ConditionalMargin
from npcc.core.backends._history import OneStepMargin
from npcc.core.margin import auxiliary_nodes
from tests.conftest import (
  ARForecaster,
  FeatureHungryBackend,
  LinearGaussianBackend,
  NormalQuantileBackend,
  normal_density_y,
  normal_quantiles,
)

#: The nodes the auxiliary feature is averaged over, as a column of rows.
NODES = auxiliary_nodes(dtype=torch.float64, device=torch.device("cpu"))


def responses(n: int = 60, seed: int = 3) -> torch.Tensor:
  """``n`` standard normal responses."""
  generator = torch.Generator().manual_seed(seed)
  return torch.randn(n, generator=generator, dtype=torch.float64)


def hungry(seed: int | None = 0, *, pit_folds: int = 5) -> FeatureHungryBackend:
  """The feature-hungry fake on the identity scale, unfitted."""
  return FeatureHungryBackend(
    transform="identity",
    device="cpu",
    pit_folds=pit_folds,
    noise_feature_seed=seed,
  )


def test_an_unconditional_fit_without_the_seed_is_refused_naming_it() -> None:
  """A backend that needs a varying feature is not handed a constant one.

  It would fail inside the third-party library with a message about features
  the caller never passed. The auxiliary feature is a modeling choice, so it
  is not drawn unless asked for, and the refusal names the setting that asks.
  """
  margin = hungry(None)

  with pytest.raises(ValueError, match="noise_feature_seed"):
    margin.fit(responses())

  assert not margin.is_fitted


def test_the_auxiliary_feature_is_drawn_from_the_seed_and_read_at_nodes() -> (
  None
):
  """The backend is fitted on ``N(0, 1)`` draws and predicts at fixed nodes.

  A fit on a constant column is refused by the real learners; a prediction
  at anything other than fixed rows would make the margin a different
  distribution at every call.
  """
  y = responses()
  margin = hungry(7, pit_folds=1).fit(y)

  expected = torch.randn(
    (60, 1),
    generator=torch.Generator().manual_seed(7),
    dtype=torch.float64,
  )
  torch.testing.assert_close(margin.fitted_on[0], expected)

  margin.cdf(responses(5, seed=4))
  assert len(margin.predicted_at) == 1
  torch.testing.assert_close(margin.predicted_at[0], NODES.unsqueeze(1))


class ScaleByFeature(ConditionalMargin):
  """Predicts ``Normal(0, (1 + xi^2)^2)`` at feature ``xi``.

  Its spread depends on where it is read, so the read-out of an
  unconditional fit shows in its answers.
  """

  requires_features = True

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    return None

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    scale = 1.0 + x[:, :1].square()
    return scale * normal_quantiles(alphas).unsqueeze(0)


def test_a_prediction_averages_the_quantile_functions_over_the_nodes() -> None:
  """The auxiliary feature is averaged out, not read at one value.

  A backend's answer varies with the feature value it is read at, though the
  truth does not; read at one value, it keeps that value's error. The mean
  of the quantile functions at the nodes is the quantile function of
  ``Normal(0, s^2)`` with ``s`` the nodes' mean of ``1 + xi^2``.
  """
  margin = ScaleByFeature(
    transform="identity", device="cpu", noise_feature_seed=0
  )
  margin.fit(responses())
  p = torch.tensor([0.1, 0.5, 0.8], dtype=torch.float64)

  scale = (1.0 + NODES.square()).mean()

  torch.testing.assert_close(
    margin.icdf(p), scale * torch.special.ndtri(p), rtol=1e-6, atol=1e-6
  )


def test_a_margin_fitted_on_the_auxiliary_feature_refuses_x() -> None:
  """Covariates at evaluation would be read as the auxiliary feature.

  The backend never saw them, so any answer would be that of an arbitrary
  value of a feature that carries nothing about the response.
  """
  margin = hungry(0, pit_folds=1).fit(responses())
  x = torch.zeros((3, 1), dtype=torch.float64)

  with pytest.raises(ValueError, match="evaluated without x"):
    margin.pdf(responses(3), x=x)
  with pytest.raises(ValueError, match="evaluated without x"):
    margin.cdf_grid(responses(4), x=x)


def test_the_same_seed_gives_the_same_margin_and_another_one_does_not() -> None:
  """An unconditional fit is a function of the data and the seed alone.

  A feature drawn from the global generator would make two fits on the same
  data disagree, and a study's replicates unreproducible.
  """
  y = responses()
  points = responses(9, seed=5)

  first = hungry(1).fit(y)
  torch.manual_seed(123)
  again = hungry(1).fit(y)
  other = hungry(2).fit(y)

  torch.testing.assert_close(first.pdf(points), again.pdf(points))
  torch.testing.assert_close(first.fitted_cdf(), again.fitted_cdf())
  assert not torch.allclose(first.pdf(points), other.pdf(points))


def test_each_fold_is_fitted_on_its_rows_of_the_auxiliary_feature() -> None:
  """Cross-fitting refits on the feature the margin was fitted on.

  A fold refitted on the constant column the margin is read at would be
  refused by the real learners, and a fold refitted on a fresh draw would not
  be the margin's model without the fold's rows.
  """
  y = responses()
  margin = hungry(0).fit(y)
  full = margin.fitted_on[0]

  pit = margin.fitted_cdf()

  assert bool(torch.isfinite(pit).all())
  folds = margin.fitted_on[1:]
  assert len(folds) == 5
  assert sum(fold.shape[0] for fold in folds) == 4 * y.shape[0]
  for fold in folds:
    assert bool(torch.isin(fold, full).all())
  for rows in margin.predicted_at:
    torch.testing.assert_close(rows, NODES.unsqueeze(1))


def test_duplicate_responses_share_a_fold_despite_the_feature() -> None:
  """A repeated response stays out of its own context.

  The folds group rows equal in features and response, and every
  unconditional row has the same feature where it is read, so equal
  responses must land in one fold even though their auxiliary draws differ.
  """
  base = responses(30)
  y = torch.cat([base, base])
  margin = hungry(0).fit(y)
  margin.fitted_cdf()

  for fold in margin.fitted_on[1:]:
    held = y.shape[0] - fold.shape[0]
    assert held % 2 == 0


def test_a_conditional_fit_ignores_the_seed() -> None:
  """The setting adds nothing to a margin that has covariates.

  The auxiliary feature stands in for absent conditioning; added beside a
  real covariate it would change the conditional law's estimate.
  """
  x = responses(60, seed=8).reshape(-1, 1)
  margin = hungry(0, pit_folds=1).fit(responses(), x=x)

  torch.testing.assert_close(margin.fitted_on[0], x)


def test_a_backend_without_the_requirement_keeps_its_constant_column() -> None:
  """Leaving the seed unset changes nothing for a backend that needs none.

  Its unconditional fit is its fit on the constant column it is read at, so
  the hermetic backends' answers do not move.
  """
  y = responses()
  points = responses(9, seed=5)
  zeros = torch.zeros((60, 1), dtype=torch.float64)

  unconditional = LinearGaussianBackend(transform="identity", device="cpu")
  on_zeros = LinearGaussianBackend(transform="identity", device="cpu")
  unconditional.fit(y)
  on_zeros.fit(y, x=zeros)

  torch.testing.assert_close(
    unconditional.pdf(points), on_zeros.pdf(points, x=zeros[:9])
  )
  torch.testing.assert_close(unconditional.fitted_cdf(), on_zeros.fitted_cdf())


@pytest.mark.parametrize("seed", [-1, 1.5, True, "0"])
def test_a_seed_that_is_not_a_nonnegative_integer_is_refused(
  seed: object,
) -> None:
  """A malformed seed fails at construction, not at the first fit."""
  # Not an `int` on purpose, to reach the runtime check.
  bad = cast("int", seed)
  with pytest.raises(ValueError, match="noise_feature_seed"):
    NormalQuantileBackend(noise_feature_seed=bad)


def test_create_backend_forwards_the_seed(
  register_hermetic_backends: None,
) -> None:
  """A study names the setting through the registry, which must carry it."""
  del register_hermetic_backends
  margin = create_backend(
    "normal-quantile",
    transform="identity",
    quantile_table_config=QuantileTableConfig(),
    eps=1e-6,
    device="cpu",
    batch_size=None,
    noise_feature_seed=4,
  )

  assert margin.noise_feature_seed == 4


def test_a_one_step_forecaster_refuses_the_seed() -> None:
  """A forecaster reads its own past and has no use for the feature.

  Drawn into its history, the feature would sit in every window as a
  covariate that was never observed.
  """
  with pytest.raises(ValueError, match="noise_feature_seed"):
    ARForecaster(context_length=4, noise_feature_seed=0)


def test_the_tabular_adapters_declare_the_requirement() -> None:
  """Each tabular learner refuses constant features, so each says so.

  An adapter left at the inherited ``False`` would fit an unconditional
  margin on a constant column, which the library then refuses.
  """
  assert TabPFNQuantileBackend.requires_features
  for module, name in (
    ("npcc.core.backends.tabicl", "TabICLBackend"),
    ("npcc.core.backends.nori", "NoriBackend"),
  ):
    adapter = getattr(pytest.importorskip(module), name)
    assert issubclass(adapter, ConditionalMargin)
    assert adapter.requires_features
  assert not OneStepMargin.requires_features


def test_an_unconditional_tabpfn_margin_reads_the_truth(
  patch_tabpfn: None,
) -> None:
  """The TabPFN adapter fits without ``x`` once the seed is set.

  Its fake refuses constant features as TabPFN does, so this is the fit the
  unconditional setting makes, end to end through the adapter.
  """
  del patch_tabpfn
  y = torch.tensor([0.3, 0.5, 0.7], dtype=torch.float64)
  margin = TabPFNQuantileBackend(device="cpu")

  with pytest.raises(ValueError, match="noise_feature_seed"):
    margin.fit(torch.full((10,), 0.5, dtype=torch.float64))

  margin = TabPFNQuantileBackend(device="cpu", noise_feature_seed=0)
  margin.fit(torch.full((10,), 0.5, dtype=torch.float64))

  torch.testing.assert_close(margin.pdf(y), normal_density_y(y))
