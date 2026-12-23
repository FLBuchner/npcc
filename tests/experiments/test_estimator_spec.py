"""Estimator specifications: what their id hashes, and what they refuse."""

from __future__ import annotations

from pathlib import Path

import pytest

from npcc.core.controls import FitControlsRosenblattBicop
from npcc.core.errors import EstimatorConfigError
from npcc.experiments.config import EstimatorSpec


def test_estimator_id_stable_and_label_independent() -> None:
  """An id that moved with the label, or between runs, would re-seed a run.

  ``estimator_id`` seeds each estimator's torch RNG and joins result rows.
  """
  a = EstimatorSpec(label="a", backend="tabpfn-quantiles", transform="logit")
  b = EstimatorSpec(label="b", backend="tabpfn-quantiles", transform="logit")
  # Recomputing is stable and independent of the display label.
  assert a.estimator_id == a.estimator_id
  assert a.estimator_id == b.estimator_id
  # Golden hash locks the canonicalization (backend/transform/backend_kwargs).
  assert (
    a.estimator_id
    == "eaf54a98cc1b68d623481297d830f5c1c4f8fe9d373dc9f73d4c1e10f5d33999"
  )


def test_the_identity_feature_transform_keeps_every_estimator_id() -> None:
  """A default that entered the hash would re-seed every run already made.

  ``estimator_id`` seeds each estimator's torch RNG and joins result rows, so
  the identity must hash exactly as an estimator from before the setting.
  """
  spec = EstimatorSpec(label="a", backend="tabpfn-quantiles", transform="logit")
  assert spec.feature_transform == "identity"
  assert "feature_transform" not in spec.canonical_dict()
  assert (
    spec.estimator_id
    == "eaf54a98cc1b68d623481297d830f5c1c4f8fe9d373dc9f73d4c1e10f5d33999"
  )


def test_a_feature_transform_is_its_own_estimator() -> None:
  """qnorm features are another estimator: another id, and its controls say so.

  The screen pairs the two on the same cells; sharing an id would make them
  one estimator to the runner's resume check and to every join on the id,
  and a spec that did not forward the setting would fit both on ``u``.
  """
  base = EstimatorSpec(
    label="tabpfn-v3", backend="tabpfn-quantiles", transform="probit"
  )
  qnorm = EstimatorSpec(
    label="tabpfn-v3-qnorm",
    backend="tabpfn-quantiles",
    transform="probit",
    feature_transform="probit",
  )
  assert qnorm.estimator_id != base.estimator_id
  assert qnorm.canonical_dict()["feature_transform"] == "probit"
  controls = qnorm.controls(
    FitControlsRosenblattBicop,
    device="cpu",
    projection_grid_size=30,
    batch_size=None,
  )
  assert controls.feature_transform == "probit"
  assert controls.to_dict()["feature_transform"] == "probit"


def test_an_external_estimator_refuses_a_feature_transform(
  tmp_path: Path,
) -> None:
  """Nothing hands the setting to an R script, so it must not be accepted."""
  script = tmp_path / "fit.R"
  script.write_text("# fits on the copula scale\n")
  with pytest.raises(EstimatorConfigError, match="feature_transform must be"):
    EstimatorSpec(
      label="r",
      backend="gamcopula",
      transform="identity",
      kind="external_r",
      script=str(script),
      feature_transform="probit",
    )
