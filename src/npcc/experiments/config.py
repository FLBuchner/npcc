"""Estimator specifications: a registry backend, its transform and settings.

An :class:`EstimatorSpec` names one copula estimator -- a
:class:`~npcc.core.bicop.RosenblattBicop` on a registry backend, or an R
script run on its own -- and hashes its effective configuration into a stable
id. The application reads them from its TOML file through
:func:`_parse_estimator`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeVar, cast, get_args

from npcc.core.controls import FitControlsRosenblattBicop, Transform
from npcc.core.errors import (
  EstimatorConfigError,
  InvalidBackendKwargsError,
  UnknownBackendError,
)
from npcc.core.registry import available_backends, validate_backend_kwargs

__all__ = ["EstimatorKind", "EstimatorSpec"]

ControlsT = TypeVar("ControlsT", bound=FitControlsRosenblattBicop)

#: How an estimator is fitted: ``"backend"`` is a ``RosenblattBicop`` on a
#: registry backend, ``"external_r"`` a script run by
#: :mod:`npcc.experiments._external`.
EstimatorKind = Literal["backend", "external_r"]


@dataclass(frozen=True)
class EstimatorSpec:
  """One estimator: a registry backend + transform + its own hyperparameters.

  ``backend_kwargs`` are validated against the backend's allow-list at
  construction; ``estimator_id`` is a stable content hash of the *effective*
  config (``backend``/``transform``/``backend_kwargs``, not the display
  ``label``), used to seed per-estimator RNG and join result rows.

  ``feature_transform`` is the controls' setting of that name, the map the
  copula-scale conditioning score passes through before it reaches the
  backend. It enters ``estimator_id`` only when it is not the identity, so an
  estimator that leaves it out hashes ``backend``, ``transform`` and
  ``backend_kwargs`` alone: the id, and so the torch seed, that the result
  rows stored under it carry.

  An ``external_r`` estimator is instead a ``script`` that fits and predicts
  on its own; ``backend`` names the method in the result tables, and its
  ``transform`` is ``"identity"`` because the script fits on the copula
  scale. Its ``estimator_id`` also hashes the script's content, so an edited
  script is a new estimator, and a ``--resume`` refuses to mix the two.
  """

  label: str
  backend: str
  transform: Transform
  backend_kwargs: Mapping[str, object] = field(default_factory=dict)
  kind: EstimatorKind = "backend"
  #: The method's script, relative to the working directory unless absolute.
  script: str | None = None
  feature_transform: Transform = "identity"
  #: SHA-256 of the script's content, read at construction.
  script_sha256: str | None = field(default=None, init=False)

  def __post_init__(self) -> None:
    if not self.label:
      raise EstimatorConfigError("Estimator label must be non-empty.")
    if self.kind not in get_args(EstimatorKind):
      raise EstimatorConfigError(
        f"kind must be one of {list(get_args(EstimatorKind))}; "
        f"got {self.kind!r} for {self.label!r}"
      )
    if self.kind == "external_r":
      self._check_external()
      return
    if self.script is not None:
      raise EstimatorConfigError(
        f"script must be omitted for kind='backend'; got {self.script!r} for "
        f"{self.label!r}. Set kind = 'external_r' to run a script."
      )
    if self.backend not in available_backends():
      raise UnknownBackendError(
        f"Unknown backend {self.backend!r}. Available: {available_backends()}."
      )
    if self.transform not in get_args(Transform):
      raise EstimatorConfigError(
        f"Unknown transform {self.transform!r}. "
        f"Allowed: {list(get_args(Transform))}."
      )
    if self.feature_transform not in get_args(Transform):
      raise EstimatorConfigError(
        f"feature_transform must be one of {list(get_args(Transform))}; got "
        f"{self.feature_transform!r} for {self.label!r}"
      )
    frozen = MappingProxyType(deepcopy(dict(self.backend_kwargs)))
    validate_backend_kwargs(self.backend, frozen)
    object.__setattr__(self, "backend_kwargs", frozen)

  def _check_external(self) -> None:
    """Refuse what a script cannot honor, then fingerprint the script."""
    if not self.backend:
      raise EstimatorConfigError(
        f"backend must name the method of the external_r estimator "
        f"{self.label!r}; got an empty string"
      )
    if self.transform != "identity":
      raise EstimatorConfigError(
        f"transform must be 'identity' for the external_r estimator "
        f"{self.label!r}, whose script fits on the copula scale; "
        f"got {self.transform!r}"
      )
    if self.feature_transform != "identity":
      raise EstimatorConfigError(
        f"feature_transform must be 'identity' for the external_r estimator "
        f"{self.label!r}, since nothing forwards it to its script; got "
        f"{self.feature_transform!r}"
      )
    if self.backend_kwargs:
      raise EstimatorConfigError(
        f"backend_kwargs must be empty for the external_r estimator "
        f"{self.label!r}, since nothing forwards them to its script; got "
        f"{dict(self.backend_kwargs)}. Set the method's options in the script."
      )
    if self.script is None or not Path(self.script).is_file():
      raise EstimatorConfigError(
        f"script must name an existing file for the external_r estimator "
        f"{self.label!r}; got {self.script!r}, resolved against {Path.cwd()}"
      )
    digest = hashlib.sha256(Path(self.script).read_bytes()).hexdigest()
    object.__setattr__(self, "backend_kwargs", MappingProxyType({}))
    object.__setattr__(self, "script_sha256", digest)

  def canonical_dict(self) -> dict[str, object]:
    """The effective config, exactly as forwarded at runtime (for hashing)."""
    if self.kind == "external_r":
      return {
        "kind": self.kind,
        "backend": self.backend,
        "transform": self.transform,
        "script": self.script,
        "script_sha256": self.script_sha256,
      }
    settings: dict[str, object] = {
      "backend": self.backend,
      "transform": self.transform,
      "backend_kwargs": dict(self.backend_kwargs),
    }
    # Only when set, so that the identity hashes as the three keys alone:
    # the id every stored result row of such an estimator carries.
    if self.feature_transform != "identity":
      settings["feature_transform"] = self.feature_transform
    return settings

  @property
  def estimator_id(self) -> str:
    """Stable content hash of :meth:`canonical_dict`."""
    encoded = json.dumps(
      self.canonical_dict(), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()

  def controls(
    self,
    cls: type[ControlsT],
    *,
    device: str | None,
    projection_grid_size: int,
    batch_size: int | None,
  ) -> ControlsT:
    """Fit controls for this estimator, under a study's run settings.

    Parameters
    ----------
    cls : type
        :class:`~npcc.core.controls.FitControlsRosenblattBicop` or a subclass.
    device : str or None
        The run's device.
    projection_grid_size : int
        The grid's Sinkhorn projection size.
    batch_size : int or None
        The grid's inference batch size.

    Returns
    -------
    FitControlsRosenblattBicop
        An instance of ``cls``.

    Raises
    ------
    EstimatorConfigError
        If the estimator is not a registry backend.
    """
    if self.kind != "backend":
      raise EstimatorConfigError(
        f"controls must be built for a kind='backend' estimator; got "
        f"kind={self.kind!r} for {self.label!r}, which runs its own script"
      )
    return cls(
      backend=self.backend,
      transform=self.transform,
      feature_transform=self.feature_transform,
      device=device,
      projection_grid_size=projection_grid_size,
      batch_size=batch_size,
      backend_kwargs=dict(self.backend_kwargs),
    )


def _parse_estimator(entry: Mapping[str, object]) -> EstimatorSpec:
  """Build an :class:`EstimatorSpec` from one ``[[grid.estimators]]`` table."""
  try:
    label = str(entry["label"])
    backend = str(entry["backend"])
    transform = str(entry["transform"])
  except KeyError as exc:
    raise EstimatorConfigError(
      f"Estimator entry is missing required key: {exc}."
    ) from exc
  raw = entry.get("backend_kwargs", {})
  if not isinstance(raw, dict):
    raise InvalidBackendKwargsError("backend_kwargs must be a TOML table.")
  script = entry.get("script")
  return EstimatorSpec(
    label=label,
    backend=backend,
    # `__post_init__` refuses any string that is not a transform or a kind.
    transform=cast("Transform", transform),
    backend_kwargs={str(k): v for k, v in raw.items()},
    kind=cast("EstimatorKind", str(entry.get("kind", "backend"))),
    script=None if script is None else str(script),
    feature_transform=cast(
      "Transform", str(entry.get("feature_transform", "identity"))
    ),
  )
