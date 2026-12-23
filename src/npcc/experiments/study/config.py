"""The study configuration: the swept axes and the settings shared by every cell.

A study is declared in a TOML file with a ``[study]`` table and an optional
``[run]`` table; :func:`load_study` reads it. Every grid value is
configuration: the axes are lists, swept as a product, and a cell is one
point of the product,

    setting x DGP x d x n x margin backend x pit_folds x replicate.

Within a cell the margins are fitted once and every copula estimator -- each
decomposition, each copula backend, each mixture member, and the
independence copula -- is fitted on the same copula-scale data. The TLL
reference of the unconditional setting has margins of its own, kernel
density estimates, so it runs in cells of its own, under the backend name
``"tll"``. A key the TOML leaves out takes the dataclass default, so each
default is written once, on the field; a key the loader does not know is
refused rather than ignored.

**Backends and settings.** A backend is a plain axis. A tabular backend
serves the unconditional and i.i.d. settings, a backend requiring
chronological history the forecasting one, and a cell is formed only where
the two agree, so one list may name both kinds; a backend that serves none
of the configured settings is refused.

**Seeds.** A cell's truth, training sample and test sample depend on the
study's name, the DGP, ``d`` and the replicate alone, so every ``n``, arm
and backend of a replicate faces the same truth and test points, and their
differences are paired.

**Resume.** A cell's key names its axes, and its DGP's parameters through a
short hash, so growing an axis keeps every finished cell. The signature
:meth:`StudyConfig.signature` hashes only what changes what a cell computes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast, get_args

from npcc.core import Transform
from npcc.core.registry import (
  backend_spec,
  documented_n_range,
  validate_backend_kwargs,
)

__all__ = [
  "DECOMPOSITIONS",
  "METRICS",
  "REFERENCES",
  "SETTINGS",
  "TLL",
  "Cell",
  "Decomposition",
  "DgpSpec",
  "ForecastingSpec",
  "Metric",
  "Reference",
  "ReferenceArm",
  "Setting",
  "StudyConfig",
  "load_study",
  "refuse_forecasting",
]

logger = logging.getLogger(__name__)

#: Which conditional distribution a cell estimates: ``Z`` constant, ``Z``
#: the regressors, or ``Z`` the series' past.
Setting = Literal["unconditional", "iid", "forecasting"]
#: The two decompositions of the conditional copula.
Decomposition = Literal["chain", "vine"]
#: The scores a cell reports. ``kl`` is the joint Kullback--Leibler
#: divergence from the truth, ``copula_kl`` the copula's alone at the true
#: probability integral transforms; ``energy`` and ``variogram`` need draws.
Metric = Literal["log", "kl", "copula_kl", "energy", "variogram"]
#: Non-ICL estimators fitted beside the ICL ones; unconditional only.
Reference = Literal["tll"]

SETTINGS: tuple[Setting, ...] = get_args(Setting)
DECOMPOSITIONS: tuple[Decomposition, ...] = get_args(Decomposition)
METRICS: tuple[Metric, ...] = get_args(Metric)
REFERENCES: tuple[Reference, ...] = get_args(Reference)

#: The backend name of the TLL reference's cells: kernel-density margins
#: and a TLL vine from pyvinecopulib.
TLL = "tll"


def refuse_forecasting() -> None:
  """Refuse the forecasting setting, which this runner does not run yet.

  Raises
  ------
  NotImplementedError
      Always.
  """
  raise NotImplementedError(
    "The forecasting setting is not implemented in the study runner yet: it "
    "waits on the core forecasting path of the ts-decompositions work "
    "(prequential pseudo-observations for both decompositions and "
    "RosenblattDist.fitted_logpdf) and on the series DGP. Drop "
    "'forecasting' from study.settings until then."
  )


def _serves(backend: str) -> tuple[Setting, ...]:
  """The settings a registered backend serves, by its declared history."""
  if backend == TLL:
    return ("unconditional",)
  if backend_spec(backend).requires_chronological_history:
    return ("forecasting",)
  return ("unconditional", "iid")


def _digest(payload: object) -> str:
  """SHA-256 of a JSON payload with sorted keys."""
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
  return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class DgpSpec:
  """A named data-generating process: a kind and its parameters.

  The truth of a cell is ``draw_dgp(kind, d, seed=..., **params)`` from
  :mod:`npcc.experiments.dgps`, with ``unconditional_params`` added in the
  unconditional setting, where the drawn truth must have no covariates.

  Attributes
  ----------
  label : str
      The name it is reported under; unique within a study.
  kind : str
      The kind ``draw_dgp`` draws, such as ``"A"``.
  params : mapping of str to object, default={}
      Its parameters; any left out take its defaults.
  unconditional_params : mapping of str to object, default={}
      Parameters added in the unconditional setting, such as the fixed
      covariate value.
  """

  label: str
  kind: str
  params: Mapping[str, object] = field(default_factory=dict)
  unconditional_params: Mapping[str, object] = field(default_factory=dict)

  def __post_init__(self) -> None:
    if not self.label or "__" in self.label:
      raise ValueError(
        f"dgp label must be non-empty and free of '__', which separates a "
        f"cell key's axes; got {self.label!r}"
      )
    if not self.kind:
      raise ValueError(f"dgp kind must be non-empty for {self.label!r}")
    overlap = sorted(set(self.params) & set(self.unconditional_params))
    if overlap:
      raise ValueError(
        f"dgp {self.label!r} must not set {overlap} in both params and "
        "unconditional_params"
      )
    for name in ("params", "unconditional_params"):
      value = MappingProxyType(dict(getattr(self, name)))
      object.__setattr__(self, name, value)

  def params_for(self, setting: str) -> dict[str, object]:
    """The parameters ``draw_dgp`` receives in ``setting``.

    Parameters
    ----------
    setting : str
        The cell's setting.

    Returns
    -------
    dict of str to object
        :attr:`params`, plus :attr:`unconditional_params` when unconditional.
    """
    extra = self.unconditional_params if setting == "unconditional" else {}
    return {**self.params, **extra}

  def canonical_dict(self) -> dict[str, object]:
    """The spec as it is hashed: kind and parameters, not the label."""
    return {
      "kind": self.kind,
      "params": dict(self.params),
      "unconditional_params": dict(self.unconditional_params),
    }

  @property
  def key(self) -> str:
    """The label and a short hash of the parameters, for a cell's key."""
    return f"{self.label}-{_digest(self.canonical_dict())[:8]}"

  def __hash__(self) -> int:
    # The parameter mappings are read-only views of dicts, which do not
    # hash; the key carries the label and every parameter.
    return hash(self.key)


@dataclass(frozen=True)
class ForecastingSpec:
  """The forecasting setting's own settings, validated but not yet run.

  Attributes
  ----------
  context_lengths : tuple of int
      The forecasters' context windows ``L``, in steps; an axis.
  test_steps : int
      The number of one-step-ahead test steps after the training series.
  history : {"pit"}, default="pit"
      What a copula regression reads of the past: the probability integral
      transforms alone.
  quantile_levels : int, or None, default=None
      A subset of the backend's native levels to read out from; refused
      until the core read-out supports one.
  """

  context_lengths: tuple[int, ...]
  test_steps: int
  history: Literal["pit"] = "pit"
  quantile_levels: int | None = None

  def __post_init__(self) -> None:
    _distinct("forecasting.context_lengths", self.context_lengths)
    for value in self.context_lengths:
      _positive("forecasting.context_lengths", value)
    _positive("forecasting.test_steps", self.test_steps)
    if self.history != "pit":
      raise ValueError(
        f"study.forecasting.history must be 'pit', the only past a copula "
        f"regression reads; got {self.history!r}"
      )
    if self.quantile_levels is not None:
      raise NotImplementedError(
        "study.forecasting.quantile_levels must be left out: a read-out from "
        "a subset of a backend's native levels is not in core yet."
      )


@dataclass(frozen=True)
class ReferenceArm:
  """The arm every other is compared with, case by case, in the summaries.

  Attributes
  ----------
  backend : str
      The margins' backend, or ``"tll"``.
  decomposition : str
      ``"chain"``, ``"vine"`` or ``"independence"``.
  copula_backend : str, or None, default=None
      The copula's backend; ``None`` for the margins' own, or ``"none"`` for
      the independence copula.
  k : int, or None, default=None
      The mixture size; ``None`` for the study's ``k_max``. Where a mixture
      holds fewer members, its largest is the reference.
  pit_folds : int, or None, default=None
      ``None`` for the first entry of the study's ``pit_folds``.
  """

  backend: str
  decomposition: str
  copula_backend: str | None = None
  k: int | None = None
  pit_folds: int | None = None


@dataclass(frozen=True)
class Cell:
  """One point of the study's product: what is fitted once and scored.

  Attributes
  ----------
  setting : {"unconditional", "iid", "forecasting"}
      The conditioning.
  dgp : DgpSpec
      The data-generating process.
  d : int
      The number of variables.
  n : int
      The training sample size.
  backend : str
      The margins' backend, or ``"tll"`` for the TLL reference.
  pit_folds : int
      Cross-fitting folds of every pseudo-observation; 1 reads them in
      sample, as the TLL reference's kernel-density margins do.
  rep : int
      The replicate, 0-based.
  """

  setting: Setting
  dgp: DgpSpec
  d: int
  n: int
  backend: str
  pit_folds: int
  rep: int

  @property
  def key(self) -> str:
    """The cell's shard directory name, unique within its study."""
    return (
      f"{self.setting}__{self.dgp.key}__d{self.d}__n{self.n}__"
      f"{self.backend}__pf{self.pit_folds}__r{self.rep}"
    )

  def axes(self) -> dict[str, object]:
    """The cell's axes, as the columns every result row carries.

    Returns
    -------
    dict
        ``cell``, ``setting``, ``dgp``, ``d``, ``n``, ``backend``,
        ``pit_folds`` and ``rep``.
    """
    return {
      "cell": self.key,
      "setting": self.setting,
      "dgp": self.dgp.label,
      "d": self.d,
      "n": self.n,
      "backend": self.backend,
      "pit_folds": self.pit_folds,
      "rep": self.rep,
    }


def _subset(name: str, values: Sequence[str], allowed: Sequence[str]) -> None:
  """Refuse an empty, repeated, or unknown entry of a list axis."""
  unknown = sorted(set(values) - set(allowed))
  if unknown:
    raise ValueError(
      f"study.{name} must name entries of {list(allowed)}; got the unknown "
      f"{unknown}"
    )
  _distinct(name, values)


def _distinct(name: str, values: Sequence[object]) -> None:
  """Refuse a list axis that is empty or repeats an entry."""
  if not values:
    raise ValueError(f"study.{name} must not be empty")
  if len(set(values)) != len(values):
    raise ValueError(f"study.{name} must not repeat an entry; got {values}")


def _positive(name: str, value: object, low: int = 1) -> None:
  """Refuse an integer setting below ``low``."""
  if type(value) is not int or value < low:
    raise ValueError(f"study.{name} must be an integer >= {low}; got {value!r}")


@dataclass(frozen=True)
class StudyConfig:
  """A study: its axes and the settings every cell shares.

  Attributes
  ----------
  name : str
      The experiment's name, which seeds every truth and sample.
  settings : tuple of str
      The settings, a subset of :data:`SETTINGS`.
  dims : tuple of int
      The dimensions ``d``, each at least 2.
  ns : tuple of int
      The training sample sizes.
  reps : int
      The number of replicates, numbered from 0.
  backends : tuple of str
      The margins' registered backends.
  dgps : tuple of DgpSpec
      The data-generating processes.
  pit_folds : tuple of int, default=(5,)
      Cross-fitting folds of every pseudo-observation -- the margins', the
      vine's h-functions' -- an axis; 1 reads them in sample.
  test_x : int, default=20
      Covariate values of the test design, drawn once per truth; one in the
      unconditional setting.
  test_per_x : int, default=500
      Test points drawn from the truth at each covariate value.
  copula_backends : tuple of str, default=()
      The copula estimators' backends; empty to use each cell's margin
      backend.
  decompositions : tuple of str, default=("chain", "vine")
      The decompositions fitted in every cell.
  decomposition_max_d : mapping of str to int, default={}
      The largest ``d`` a decomposition is fitted at, by decomposition.
  k_max : int, default=5
      Members of each decomposition's mixture; a chain has at most ``d!``.
      Every member's test log-densities are stored, so the mixture of the
      first ``k`` members is scored for every ``k <= k_max`` from one fit.
  independence : bool, default=True
      Score the independence copula on each cell's margins.
  metrics : tuple of str, default=("log", "kl", "copula_kl")
      The scores, a subset of :data:`METRICS`.
  references : tuple of str, default=()
      Non-ICL estimators, a subset of :data:`REFERENCES`, run in
      unconditional cells of their own.
  draws : int, default=1000
      Draws per test covariate value, for the energy and variogram scores.
  sample_ks : tuple of int, default=()
      Mixture sizes scored from draws; empty for ``k_max`` alone.
  reference : ReferenceArm, or None, default=None
      The arm the summaries compare every other with.
  margin_transform : str, default="identity"
      The margins' response transform.
  copula_transform : str, default="probit"
      The copula regressions' response transform, the normal score of the
      common read-out.
  feature_transform : str, default="identity"
      The transform of the copula-scale scores a copula regression
      conditions on.
  eps : float, default=1e-6
      Boundary clamp of every copula argument.
  batch_size : int, or None, default=None
      Inference batch size; ``None`` for the backend's default.
  backend_kwargs : mapping, default={}
      Backend settings, by backend name.
  forecasting : ForecastingSpec, or None, default=None
      The forecasting setting's settings; required with that setting.
  device : str, or None, default=None
      The torch device; ``None`` picks CUDA where there is one. Not part of
      the signature: a cell computes the same on any device, up to rounding.
  """

  name: str
  settings: tuple[Setting, ...]
  dims: tuple[int, ...]
  ns: tuple[int, ...]
  reps: int
  backends: tuple[str, ...]
  dgps: tuple[DgpSpec, ...]
  pit_folds: tuple[int, ...] = (5,)
  test_x: int = 20
  test_per_x: int = 500
  copula_backends: tuple[str, ...] = ()
  decompositions: tuple[Decomposition, ...] = DECOMPOSITIONS
  decomposition_max_d: Mapping[str, int] = field(default_factory=dict)
  k_max: int = 5
  independence: bool = True
  metrics: tuple[Metric, ...] = ("log", "kl", "copula_kl")
  references: tuple[Reference, ...] = ()
  draws: int = 1000
  sample_ks: tuple[int, ...] = ()
  reference: ReferenceArm | None = None
  margin_transform: Transform = "identity"
  copula_transform: Transform = "probit"
  feature_transform: Transform = "identity"
  eps: float = 1e-6
  batch_size: int | None = None
  backend_kwargs: Mapping[str, Mapping[str, object]] = field(
    default_factory=dict
  )
  forecasting: ForecastingSpec | None = None
  device: str | None = None

  def __post_init__(self) -> None:
    if not self.name or "/" in self.name:
      raise ValueError(
        f"study.name must be a non-empty name without '/'; got {self.name!r}"
      )
    _subset("settings", self.settings, SETTINGS)
    _distinct("d", self.dims)
    for d in self.dims:
      _positive("d", d, 2)
    _distinct("n", self.ns)
    for n in self.ns:
      _positive("n", n, 2)
    _positive("reps", self.reps)
    _distinct("pit_folds", self.pit_folds)
    for folds in self.pit_folds:
      _positive("pit_folds", folds)
    _positive("test_x", self.test_x)
    _positive("test_per_x", self.test_per_x)
    _positive("k_max", self.k_max)
    _subset("decompositions", self.decompositions, DECOMPOSITIONS)
    unknown = sorted(set(self.decomposition_max_d) - set(DECOMPOSITIONS))
    if unknown:
      raise ValueError(
        f"study.decomposition_max_d must be keyed by {list(DECOMPOSITIONS)}; "
        f"got the unknown {unknown}"
      )
    for value in self.decomposition_max_d.values():
      _positive("decomposition_max_d", value, 2)
    _subset("metrics", self.metrics, METRICS)
    if self.references:
      _subset("references", self.references, REFERENCES)
      if "unconditional" not in self.settings:
        raise ValueError(
          f"study.references must be empty without the unconditional "
          f"setting, the only one they run in; got {self.references}"
        )
    if {"energy", "variogram"} & set(self.metrics):
      _positive("draws", self.draws, 2)
    for k in self.sample_ks:
      if type(k) is not int or not 1 <= k <= self.k_max:
        raise ValueError(
          f"study.sample_ks must hold integers in [1, k_max={self.k_max}]; "
          f"got {list(self.sample_ks)}"
        )
    if self.sample_ks:
      _distinct("sample_ks", self.sample_ks)
    for name in ("margin_transform", "copula_transform", "feature_transform"):
      if getattr(self, name) not in get_args(Transform):
        raise ValueError(
          f"study.{name} must be one of {list(get_args(Transform))}; got "
          f"{getattr(self, name)!r}"
        )
    if not 0.0 < self.eps < 0.5:
      raise ValueError(f"study.eps must lie in (0, 0.5); got {self.eps}")
    if self.batch_size is not None:
      _positive("batch_size", self.batch_size)
    self._check_backends()
    _distinct("dgps", [g.label for g in self.dgps])
    if "forecasting" in self.settings and self.forecasting is None:
      raise ValueError(
        "the forecasting setting needs a [study.forecasting] table with "
        "context_lengths and test_steps"
      )
    if self.reference is not None:
      self._check_reference(self.reference)
    frozen = {
      name: MappingProxyType(dict(kwargs))
      for name, kwargs in self.backend_kwargs.items()
    }
    object.__setattr__(self, "backend_kwargs", MappingProxyType(frozen))
    object.__setattr__(
      self,
      "decomposition_max_d",
      MappingProxyType(dict(self.decomposition_max_d)),
    )

  def _check_backends(self) -> None:
    """Refuse an unknown backend, one no setting uses, or stray kwargs."""
    _distinct("backends", self.backends)
    if self.copula_backends:
      _distinct("copula_backends", self.copula_backends)
    for role, names in (
      ("backends", self.backends),
      ("copula_backends", self.copula_backends),
    ):
      for name in names:
        if name == TLL:
          raise ValueError(
            f"study.{role} must not name {TLL!r}, the reference's cells; "
            "add it to study.references instead"
          )
        if not set(_serves(name)) & set(self.settings):
          raise ValueError(
            f"study.{role} entry {name!r} serves the settings "
            f"{list(_serves(name))}, none of which the study runs "
            f"({list(self.settings)}); drop it or add one of them"
          )
    used = set(self.backends) | set(self.copula_backends)
    stray = sorted(set(self.backend_kwargs) - used)
    if stray:
      raise ValueError(
        f"study.backend_kwargs must configure backends the study uses; got "
        f"{stray}, which are not among {sorted(used)}"
      )
    for name, kwargs in self.backend_kwargs.items():
      validate_backend_kwargs(name, kwargs)

  def _check_reference(self, arm: ReferenceArm) -> None:
    """Refuse a reference arm the study does not run."""
    backends = (*self.backends, *((TLL,) if self.references else ()))
    decompositions = (
      *self.decompositions,
      *(("independence",) if self.independence else ()),
    )
    if arm.backend not in backends or (
      arm.decomposition not in decompositions
      and not (arm.backend == TLL and arm.decomposition == "vine")
    ):
      raise ValueError(
        f"study.reference must name an arm the study runs: a backend among "
        f"{list(backends)} and a decomposition among {list(decompositions)}; "
        f"got {arm}"
      )
    if arm.k is not None and not 1 <= arm.k <= self.k_max:
      raise ValueError(
        f"study.reference.k must lie in [1, k_max={self.k_max}]; got {arm.k}"
      )
    if arm.pit_folds is not None and arm.pit_folds not in self.pit_folds:
      raise ValueError(
        f"study.reference.pit_folds must be one of {list(self.pit_folds)}; "
        f"got {arm.pit_folds}"
      )

  def decompositions_at(self, d: int) -> tuple[Decomposition, ...]:
    """The decompositions fitted at dimension ``d``.

    Parameters
    ----------
    d : int
        The number of variables.

    Returns
    -------
    tuple of str
        :attr:`decompositions` without those whose
        :attr:`decomposition_max_d` is below ``d``.
    """
    return tuple(
      g for g in self.decompositions if d <= self.decomposition_max_d.get(g, d)
    )

  def copula_backends_for(self, backend: str) -> tuple[str, ...]:
    """The copula backends of a cell whose margins use ``backend``.

    Parameters
    ----------
    backend : str
        The cell's margin backend.

    Returns
    -------
    tuple of str
        :attr:`copula_backends` that serve the cell's setting, or the margin
        backend alone when that list is empty.
    """
    if not self.copula_backends:
      return (backend,)
    served = set(_serves(backend))
    return tuple(b for b in self.copula_backends if set(_serves(b)) & served)

  def scored_ks(self, members: int) -> tuple[int, ...]:
    """The mixture sizes scored from draws, for a mixture of ``members``.

    Parameters
    ----------
    members : int
        The mixture's number of members, ``k_max`` or fewer for a chain.

    Returns
    -------
    tuple of int
        :attr:`sample_ks`, or ``(k_max,)``, each capped at ``members``,
        without repeats.
    """
    ks = self.sample_ks or (self.k_max,)
    return tuple(sorted({min(k, members) for k in ks}))

  def cells(self) -> list[Cell]:
    """Every cell of the study, in a fixed order.

    Returns
    -------
    list of Cell
        The product of the axes, keeping each backend only in the settings
        it serves; then, for each reference, its unconditional cells, with
        in-sample transforms.
    """
    out: list[Cell] = []
    for setting in self.settings:
      for dgp in self.dgps:
        for d in self.dims:
          for n in self.ns:
            for backend in self.backends:
              if setting not in _serves(backend):
                continue
              _warn_outside_range(backend, n)
              out.extend(
                Cell(setting, dgp, d, n, backend, folds, rep)
                for folds in self.pit_folds
                for rep in range(self.reps)
              )
            if setting == "unconditional" and TLL in self.references:
              out.extend(
                Cell(setting, dgp, d, n, TLL, 1, rep)
                for rep in range(self.reps)
              )
    return out

  def resolved_reference(self) -> ReferenceArm | None:
    """The reference arm with every default filled in.

    Returns
    -------
    ReferenceArm, or None
        ``None`` when the study names none.
    """
    arm = self.reference
    if arm is None:
      return None
    copula = arm.copula_backend
    if arm.decomposition == "independence":
      copula = "none"
    elif arm.backend == TLL:
      copula = TLL
    elif copula is None:
      copula = arm.backend
    k = (
      1 if arm.decomposition == "independence" or arm.backend == TLL else arm.k
    )
    return ReferenceArm(
      backend=arm.backend,
      decomposition=arm.decomposition,
      copula_backend=copula,
      k=self.k_max if k is None else k,
      pit_folds=(
        1
        if arm.backend == TLL
        else self.pit_folds[0]
        if arm.pit_folds is None
        else arm.pit_folds
      ),
    )

  def signature(self, base_seed: int) -> str:
    """Stable hash of everything that changes what a cell computes.

    The axes are left out: a cell is keyed by its own, so a grid that grows
    resumes on top of the cells it has. ``batch_size``, ``device`` and the
    summaries' reference arm are left out too, as they change throughput or
    the summaries, not any cell's results.

    Parameters
    ----------
    base_seed : int
        The run's base seed.

    Returns
    -------
    str
        A SHA-256 hex digest.
    """
    payload: dict[str, Any] = {
      "study": "npcc-study/1",
      "name": self.name,
      "base_seed": base_seed,
      "test_x": self.test_x,
      "test_per_x": self.test_per_x,
      "copula_backends": list(self.copula_backends),
      "decompositions": list(self.decompositions),
      "decomposition_max_d": dict(self.decomposition_max_d),
      "k_max": self.k_max,
      "independence": self.independence,
      "metrics": list(self.metrics),
      "draws": self.draws,
      "sample_ks": list(self.sample_ks),
      "margin_transform": self.margin_transform,
      "copula_transform": self.copula_transform,
      "feature_transform": self.feature_transform,
      "eps": self.eps,
      "backend_kwargs": {k: dict(v) for k, v in self.backend_kwargs.items()},
      "forecasting": self._forecasting_echo(),
    }
    return _digest(payload)

  def _forecasting_echo(self) -> dict[str, object] | None:
    if self.forecasting is None:
      return None
    return {
      "context_lengths": list(self.forecasting.context_lengths),
      "test_steps": self.forecasting.test_steps,
      "history": self.forecasting.history,
    }

  def echo(self) -> dict[str, object]:
    """The resolved configuration, as written beside the result tables.

    Returns
    -------
    dict
        Every setting, each DGP with its key.
    """
    reference = self.resolved_reference()
    return {
      "name": self.name,
      "settings": list(self.settings),
      "d": list(self.dims),
      "n": list(self.ns),
      "reps": self.reps,
      "backends": list(self.backends),
      "pit_folds": list(self.pit_folds),
      "test_x": self.test_x,
      "test_per_x": self.test_per_x,
      "copula_backends": list(self.copula_backends),
      "decompositions": list(self.decompositions),
      "decomposition_max_d": dict(self.decomposition_max_d),
      "k_max": self.k_max,
      "independence": self.independence,
      "metrics": list(self.metrics),
      "references": list(self.references),
      "draws": self.draws,
      "sample_ks": list(self.sample_ks),
      "reference": None if reference is None else vars(reference),
      "margin_transform": self.margin_transform,
      "copula_transform": self.copula_transform,
      "feature_transform": self.feature_transform,
      "eps": self.eps,
      "batch_size": self.batch_size,
      "backend_kwargs": {k: dict(v) for k, v in self.backend_kwargs.items()},
      "dgps": [
        {"label": g.label, "key": g.key, **g.canonical_dict()}
        for g in self.dgps
      ],
      "forecasting": self._forecasting_echo(),
      "device": self.device,
    }


def _warn_outside_range(backend: str, n: int) -> None:
  """Log a cell whose sample size is outside the backend's documented one."""
  documented = documented_n_range(backend)
  if documented is None:
    return
  low, high = documented
  if (low is not None and n < low) or (high is not None and n > high):
    logger.warning(
      "n=%d is outside %s's documented range %s", n, backend, documented
    )


#: The ``[study]`` list keys and the field each fills.
_LIST_KEYS: dict[str, str] = {
  "settings": "settings",
  "d": "dims",
  "n": "ns",
  "backends": "backends",
  "pit_folds": "pit_folds",
  "copula_backends": "copula_backends",
  "decompositions": "decompositions",
  "metrics": "metrics",
  "references": "references",
  "sample_ks": "sample_ks",
}
_SCALAR_KEYS: tuple[str, ...] = (
  "name",
  "reps",
  "test_x",
  "test_per_x",
  "k_max",
  "independence",
  "draws",
  "margin_transform",
  "copula_transform",
  "feature_transform",
  "eps",
  "batch_size",
)
_TABLE_KEYS: tuple[str, ...] = (
  "dgps",
  "forecasting",
  "backend_kwargs",
  "decomposition_max_d",
  "reference",
)
_REQUIRED: tuple[str, ...] = (
  "name",
  "settings",
  "d",
  "n",
  "reps",
  "backends",
  "dgps",
)
_RUN_KEYS: tuple[str, ...] = ("device",)


def _table(value: object, name: str) -> Mapping[str, Any]:
  """A TOML table, refusing anything else under its name."""
  if not isinstance(value, Mapping):
    raise TypeError(f"{name} must be a table; got {type(value).__name__}")
  return cast("Mapping[str, Any]", value)


def _refuse_unknown(
  name: str, table: Mapping[str, Any], known: Sequence[str]
) -> None:
  """Refuse a key the loader would otherwise ignore."""
  unknown = sorted(set(table) - set(known))
  if unknown:
    raise ValueError(
      f"{name} must hold only the keys {sorted(known)}; got the unknown "
      f"{unknown}"
    )


def _parse_dgp(entry: object) -> DgpSpec:
  """One ``[[study.dgps]]`` table."""
  table = _table(entry, "study.dgps entry")
  known = ("label", "kind", "params", "unconditional_params")
  _refuse_unknown("study.dgps entry", table, known)
  try:
    return DgpSpec(
      label=str(table["label"]),
      kind=str(table["kind"]),
      params=_table(table.get("params", {}), "study.dgps.params"),
      unconditional_params=_table(
        table.get("unconditional_params", {}),
        "study.dgps.unconditional_params",
      ),
    )
  except KeyError as exc:
    raise ValueError(f"study.dgps entry is missing the key {exc}") from exc


def _parse_forecasting(value: object) -> ForecastingSpec:
  """The ``[study.forecasting]`` table."""
  table = _table(value, "study.forecasting")
  known = ("context_lengths", "test_steps", "history", "quantile_levels")
  _refuse_unknown("study.forecasting", table, known)
  try:
    return ForecastingSpec(
      context_lengths=tuple(table["context_lengths"]),
      test_steps=table["test_steps"],
      history=table.get("history", "pit"),
      quantile_levels=table.get("quantile_levels"),
    )
  except KeyError as exc:
    raise ValueError(f"study.forecasting is missing the key {exc}") from exc


def _parse_reference(value: object) -> ReferenceArm:
  """The ``[study.reference]`` table."""
  table = _table(value, "study.reference")
  known = ("backend", "decomposition", "copula_backend", "k", "pit_folds")
  _refuse_unknown("study.reference", table, known)
  try:
    return ReferenceArm(**{k: table[k] for k in known if k in table})
  except TypeError as exc:
    raise ValueError(
      f"study.reference must name a backend and a decomposition; {exc}"
    ) from exc


def load_study(path: str | Path) -> StudyConfig:
  """Load and validate a study from a TOML file.

  Parameters
  ----------
  path : str or pathlib.Path
      The TOML file, with a ``[study]`` table and an optional ``[run]`` one.

  Returns
  -------
  StudyConfig
      The validated study.

  Raises
  ------
  ValueError
      If a key is missing, unknown, or out of range, or an axis names
      something that does not exist.
  TypeError
      If a table holds another type than a table.
  UnknownBackendError
      If a backend is not registered.
  NotImplementedError
      If the study runs the forecasting setting, which is validated first.
  """
  with Path(path).open("rb") as fh:
    data = tomllib.load(fh)
  _refuse_unknown("the study file", data, ("study", "run"))
  study = _table(data.get("study"), "[study]")
  run = _table(data.get("run", {}), "[run]")
  _refuse_unknown("[study]", study, (*_LIST_KEYS, *_SCALAR_KEYS, *_TABLE_KEYS))
  _refuse_unknown("[run]", run, _RUN_KEYS)
  missing = [k for k in _REQUIRED if k not in study]
  if missing:
    raise ValueError(f"[study] is missing the required keys {missing}")
  raw_dgps = study["dgps"]
  if not isinstance(raw_dgps, list):
    raise TypeError("study.dgps must be an array of tables ([[study.dgps]])")
  kwargs = _table(study.get("backend_kwargs", {}), "study.backend_kwargs")
  fields: dict[str, Any] = {
    field_name: tuple(study[key])
    for key, field_name in _LIST_KEYS.items()
    if key in study
  }
  fields.update({key: study[key] for key in _SCALAR_KEYS if key in study})
  fields["dgps"] = tuple(_parse_dgp(e) for e in raw_dgps)
  fields["backend_kwargs"] = {
    name: _table(v, f"study.backend_kwargs.{name}")
    for name, v in kwargs.items()
  }
  fields["decomposition_max_d"] = dict(
    _table(study.get("decomposition_max_d", {}), "study.decomposition_max_d")
  )
  if "forecasting" in study:
    fields["forecasting"] = _parse_forecasting(study["forecasting"])
  if "reference" in study:
    fields["reference"] = _parse_reference(study["reference"])
  fields["device"] = run.get("device")
  config = StudyConfig(**fields)
  if "forecasting" in config.settings:
    refuse_forecasting()
  return config
