"""The study configuration: the swept axes and the settings shared by every cell.

A study is declared in a TOML file with a ``[study]`` table and an optional
``[run]`` table; :func:`load_study` reads it. Every grid value is
configuration: the axes are lists, swept as a product, and a cell is one
point of the product,

    setting x DGP x d x n x margin backend x pit_folds x replicate,

with, in the forecasting setting, the context length ``L`` and the native
levels read out in place of ``pit_folds``. A backend capped by
``backend_max_d`` is left out above its largest ``d``. The cells run
replicate-major: every cell of replicate 0, then of replicate 1, and so on,
so a run cut short leaves each replicate whole and the design balanced.

Within a cell the margins are fitted once and every copula estimator -- each
decomposition, each copula backend, each mixture member, the independence
copula and, in an unconditional cell, each reference -- is fitted on the
same copula-scale data. A key the TOML leaves out takes the dataclass
default, so each default is written once, on the field; a key the loader
does not know is refused rather than ignored.

**Backends and settings.** A backend is a plain axis. A tabular backend
serves the unconditional and i.i.d. settings, a backend requiring
chronological history the forecasting one, and a cell is formed only where
the two agree, so one list may name both kinds; a backend that serves none
of the configured settings is refused.

**Seeds.** A cell's truth, training sample and test sample depend on the
study's ``seed_name`` -- its name unless set --, the DGP, ``d`` and the
replicate alone, so every ``n``, arm and backend of a replicate faces the
same truth and test points, and their differences are paired. Two studies
with one ``seed_name`` pair the same way.

**Forecasting.** A forecasting cell's truth is a simulated series, whose
first ``n`` steps are the training part and whose last ``test_steps`` are
scored one step ahead. It runs in a study of its own: the DGPs of a study
serve all its settings, and a series truth serves no other.

**Resume.** A cell's key names its axes, its DGP's parameters through a
short hash and, in a run, the truth they draw through another, so growing an
axis keeps every finished cell and a changed DGP default keeps none. The
signature :meth:`StudyConfig.signature` hashes only what changes what a cell
computes, so neither the axes nor ``backend_max_d``, which only choose the
cells, enter it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tomllib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast, get_args

from npcc.core import QuantileTableConfig, Transform
from npcc.core._crossfit import PIT_FOLDS
from npcc.core.registry import (
  backend_spec,
  documented_n_range,
  validate_backend_kwargs,
)

__all__ = [
  "DECOMPOSITIONS",
  "HISTORIES",
  "METRICS",
  "NATIVE_LEVEL_PRESETS",
  "REFERENCES",
  "SETTINGS",
  "TLL",
  "Cell",
  "Decomposition",
  "DgpSpec",
  "ForecastingSpec",
  "History",
  "Metric",
  "Reference",
  "ReferenceArm",
  "Setting",
  "StudyConfig",
  "levels_label",
  "load_study",
]

logger = logging.getLogger(__name__)

#: Which conditional distribution a cell estimates: ``Z`` constant, ``Z``
#: the regressors, or ``Z`` the series' past.
Setting = Literal["unconditional", "iid", "forecasting"]
#: The decompositions of the conditional copula: the chain rule; the vine,
#: whose pairs beyond the first tree condition on their conditioning values
#: and the covariates; ``"svine"``, the vine under the simplifying
#: assumption, whose pairs condition on the covariates alone; and
#: ``"recal"``, independence on recalibrated margins, each copula score
#: regressed on the covariates alone, in one member.
Decomposition = Literal["chain", "vine", "svine", "recal"]
#: The scores a cell reports, both means of pointwise log ratios over test
#: points drawn from the truth: ``kl`` is the joint Kullback--Leibler
#: divergence from the truth, ``copula_kl`` the copula's alone at the true
#: probability integral transforms.
Metric = Literal["kl", "copula_kl"]
#: Non-ICL copula estimators fitted beside the ICL ones, on the same
#: margins; unconditional only.
Reference = Literal["tll"]
#: What a forecasting cell's regressions read of the past besides the
#: known covariates: their own response's probability integral transforms
#: alone, or those and the series on its original scale.
History = Literal["pit", "pit+original"]

SETTINGS: tuple[Setting, ...] = get_args(Setting)
DECOMPOSITIONS: tuple[Decomposition, ...] = get_args(Decomposition)
METRICS: tuple[Metric, ...] = get_args(Metric)
REFERENCES: tuple[Reference, ...] = get_args(Reference)
HISTORIES: tuple[History, ...] = get_args(History)

#: The copula backend of the TLL reference arm: a vine of pyvinecopulib's
#: nonparametric pair copulas, on the cell's own margins.
TLL = "tll"


def _serves(backend: str) -> tuple[Setting, ...]:
  """The settings a registered backend serves, by its declared history."""
  if backend_spec(backend).requires_chronological_history:
    return ("forecasting",)
  return ("unconditional", "iid")


def _digest(payload: object) -> str:
  """SHA-256 of a JSON payload with sorted keys."""
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
  return hashlib.sha256(encoded.encode()).hexdigest()


def _thawed(value: object) -> object:
  """``value`` with each read-only mapping in it a ``dict`` again."""
  if isinstance(value, MappingProxyType):
    return {key: _thawed(item) for key, item in value.items()}
  return value


class _FrozenMappings:
  """Pickling for a frozen dataclass whose mappings are read-only views.

  :class:`types.MappingProxyType` refuses pickle, and a process pool pickles
  everything it sends to a worker. The state travels with each view a
  ``dict``, and loading freezes it again through ``_freeze``, the step
  ``__post_init__`` ends with, without its checks: they consult the backend
  registry, which a worker need not have filled in the parent's way.
  """

  def _freeze(self) -> None:
    raise NotImplementedError

  def __getstate__(self) -> dict[str, object]:
    return {name: _thawed(value) for name, value in vars(self).items()}

  def __setstate__(self, state: Mapping[str, object]) -> None:
    for name, value in state.items():
      object.__setattr__(self, name, value)
    self._freeze()


@dataclass(frozen=True)
class DgpSpec(_FrozenMappings):
  """A named data-generating process: a kind and its parameters.

  The truth of a cell is ``draw_dgp(kind, d, seed=..., **params)`` from
  :mod:`npcc.experiments.dgps`, with ``unconditional_params`` added in the
  unconditional setting, where the drawn truth must have no covariates.

  Attributes
  ----------
  label : str
      The name it is reported under; unique within a study.
  kind : str
      The kind ``draw_dgp`` draws, passed through as written.
  params : mapping of str to object, default={}
      Its parameters; any left out take its defaults.
  unconditional_params : mapping of str to object, default={}
      Parameters added in the unconditional setting, such as the fixed
      covariate value.
  seeds_from : DgpSpec, or None, default=None
      The DGP whose seeds this one's cells draw with, in place of its own:
      the truth, both samples, the members and the timed draws. A truth
      whose builder spends its random numbers as that DGP's does then
      shares every draw it does not change, replicate by replicate, as S4's
      constant-dependence vine shares S1's vine. ``None`` for its own.
  """

  label: str
  kind: str
  params: Mapping[str, object] = field(default_factory=dict)
  unconditional_params: Mapping[str, object] = field(default_factory=dict)
  seeds_from: DgpSpec | None = None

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
    self._freeze()
    if self.seeds_from is not None and self.seeds_from.seeds_from is not None:
      raise ValueError(
        f"dgp {self.label!r} must take its seeds from a DGP that has its "
        f"own; got seeds_from {self.seeds_from.label!r}, which takes them "
        f"from {self.seeds_from.seeds_from.label!r}"
      )

  def _freeze(self) -> None:
    """Hold each mapping as a read-only view of a copy."""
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
    out: dict[str, object] = {
      "kind": self.kind,
      "params": dict(self.params),
      "unconditional_params": dict(self.unconditional_params),
    }
    # Only when set, so a DGP with seeds of its own keeps its key.
    if self.seeds_from is not None:
      out["seeds_from"] = {
        "label": self.seeds_from.label,
        **self.seeds_from.canonical_dict(),
      }
    return out

  @property
  def key(self) -> str:
    """The label and a short hash of the parameters, for a cell's key."""
    return f"{self.label}-{_digest(self.canonical_dict())[:8]}"

  @property
  def seed_key(self) -> str:
    """The key every seed of its cells is derived from: see ``seeds_from``."""
    return self.key if self.seeds_from is None else self.seeds_from.key

  def __hash__(self) -> int:
    # The parameter mappings are read-only views of dicts, which do not
    # hash; the key carries the label and every parameter.
    return hash(self.key)


#: Named native-level read-outs: every native level, Timestral's 21 and
#: TimesFM's nine, the last two on TS-ICL's grid of 99.
NATIVE_LEVEL_PRESETS: Mapping[str, tuple[float, ...] | None] = MappingProxyType(
  {
    "native": None,
    "timestral21": (0.01, *(i / 20 for i in range(1, 20)), 0.99),
    "timesfm9": tuple(i / 10 for i in range(1, 10)),
  }
)


def levels_label(levels: tuple[float, ...] | None) -> str:
  """The name a native-level subset goes by in cell keys and result rows.

  Parameters
  ----------
  levels : tuple of float, or None
      The levels kept, or ``None`` for every native level.

  Returns
  -------
  str
      The name of the preset of :data:`NATIVE_LEVEL_PRESETS` it is, else
      ``"q"`` and the number of levels kept, such as ``"q5"``.
  """
  for name, preset in NATIVE_LEVEL_PRESETS.items():
    if preset == levels:
      return name
  return f"q{len(cast('tuple[float, ...]', levels))}"


def native_table_config(
  levels: tuple[float, ...] | None,
) -> QuantileTableConfig:
  """The quantile-table configuration of every regression of a cell.

  Parameters
  ----------
  levels : tuple of float, or None
      The native levels to keep; ``None`` keeps them all.

  Returns
  -------
  QuantileTableConfig
      The default configuration, keeping ``levels`` of the native grid.
  """
  return QuantileTableConfig(native_levels=levels)


@dataclass(frozen=True)
class ForecastingSpec:
  """The forecasting setting's own settings.

  Attributes
  ----------
  context_lengths : tuple of int
      The forecasters' context windows ``L``, in steps; an axis.
  test_steps : int
      The number of steps scored one step ahead, after the ``n`` training
      steps of the series.
  history : {"pit", "pit+original"}, default="pit"
      What every regression reads of the past besides the known covariates:
      its own response's probability integral transforms alone, or also the
      ``d`` series on their original scale, as past-only covariates.
  native_levels : tuple of (tuple of float, or None), default=(None,)
      The subsets of the backends' native quantile levels every regression
      is read out at -- margins, chain factors and pair directions alike --
      ``None`` for all of them; an axis. Each is named by
      :func:`levels_label`, and two must not share a name.
  """

  context_lengths: tuple[int, ...]
  test_steps: int
  history: History = "pit"
  native_levels: tuple[tuple[float, ...] | None, ...] = (None,)

  def __post_init__(self) -> None:
    _distinct("forecasting.context_lengths", self.context_lengths)
    for value in self.context_lengths:
      _positive("forecasting.context_lengths", value, 2)
    _positive("forecasting.test_steps", self.test_steps)
    if self.history not in HISTORIES:
      raise ValueError(
        f"study.forecasting.history must be one of {list(HISTORIES)}; got "
        f"{self.history!r}"
      )
    levels = tuple(
      None if subset is None else tuple(float(v) for v in subset)
      for subset in self.native_levels
    )
    object.__setattr__(self, "native_levels", levels)
    _distinct("forecasting.native_levels", [levels_label(v) for v in levels])
    for subset in levels:
      # The core read-out's own checks, at load rather than in a cell.
      native_table_config(subset)


@dataclass(frozen=True)
class ReferenceArm:
  """The arm every other is compared with, case by case, in the summaries.

  Attributes
  ----------
  backend : str
      The margins' backend.
  decomposition : str
      ``"chain"``, ``"vine"`` or ``"independence"``.
  copula_backend : str, or None, default=None
      The copula's backend; ``None`` for the margins' own, ``"none"`` for
      the independence copula, or ``"tll"`` for the TLL reference's vine.
  k : int, or None, default=None
      The mixture size; ``None`` for the study's ``k_max``. Where a mixture
      holds fewer members, its largest is the reference.
  pit_folds : int, or None, default=None
      ``None`` for the first entry of the study's ``pit_folds``.
  context_length : int, or None, default=None
      The forecasters' context length; ``None`` for the first entry of
      ``forecasting.context_lengths``. Forecasting only.
  native_levels : str, or None, default=None
      The native levels read out, by :func:`levels_label`; ``None`` for the
      first entry of ``forecasting.native_levels``. Forecasting only.
  """

  backend: str
  decomposition: str
  copula_backend: str | None = None
  k: int | None = None
  pit_folds: int | None = None
  context_length: int | None = None
  native_levels: str | None = None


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
      The margins' backend.
  pit_folds : int
      Cross-fitting folds of every pseudo-observation; 1 reads them in
      sample. A forecasting cell reads them prequentially and keeps the
      default.
  rep : int
      The replicate, 0-based.
  context_length : int, or None, default=None
      The forecasters' context length ``L``; forecasting only.
  native_levels : tuple of float, or None, default=None
      The native levels every regression is read out at, ``None`` for all.
  truth : str, or None, default=None
      A digest of the truth the cell draws, as the runner resolves it; see
      :attr:`key`. ``None`` in :meth:`StudyConfig.cells`, which draws none.
  """

  setting: Setting
  dgp: DgpSpec
  d: int
  n: int
  backend: str
  pit_folds: int
  rep: int
  context_length: int | None = None
  native_levels: tuple[float, ...] | None = None
  truth: str | None = None

  @property
  def key(self) -> str:
    """The cell's shard directory name, unique within its study.

    The DGP's part is its label and the hash of its configured parameters
    and, once :attr:`truth` is set, the digest of the truth those resolve
    to. A DGP default that changes leaves the configured parameters alone
    but not the truth, so a resumed run computes the cell afresh rather
    than reading the old truth's.
    """
    dgp = self.dgp.key if self.truth is None else f"{self.dgp.key}.{self.truth}"
    head = f"{self.setting}__{dgp}__d{self.d}__n{self.n}__{self.backend}"
    if self.setting == "forecasting":
      return (
        f"{head}__L{self.context_length}__"
        f"{levels_label(self.native_levels)}__r{self.rep}"
      )
    return f"{head}__pf{self.pit_folds}__r{self.rep}"

  def axes(self) -> dict[str, object]:
    """The cell's axes, as the columns every result row carries.

    Returns
    -------
    dict
        ``cell``, ``setting``, ``dgp``, ``d``, ``n``, ``backend``,
        ``pit_folds``, in a forecasting cell ``context_length`` and
        ``native_levels`` (by :func:`levels_label`), and ``rep``.
    """
    axes: dict[str, object] = {
      "cell": self.key,
      "setting": self.setting,
      "dgp": self.dgp.label,
      "d": self.d,
      "n": self.n,
      "backend": self.backend,
      "pit_folds": self.pit_folds,
    }
    if self.setting == "forecasting":
      axes["context_length"] = self.context_length
      axes["native_levels"] = levels_label(self.native_levels)
    axes["rep"] = self.rep
    return axes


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
class StudyConfig(_FrozenMappings):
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
  first_rep : int, default=0
      The first replicate the study runs and summarizes: those below it keep
      their seeds and keys but form no cell. A study whose first replicates
      chose one of its own settings starts after them, so neither a run, a
      resume nor its summaries can score the setting on the data that chose
      it.
  pit_folds : tuple of int, default=(5,)
      Cross-fitting folds of every pseudo-observation -- the margins', the
      vine's h-functions' -- an axis; 1 reads them in sample.
  test_points : int, default=16384
      Test points per truth, drawn jointly with their covariates from the
      truth by a scrambled Sobol sequence, one response per covariate row.
  test_prefixes : tuple of int, default=()
      Smaller test sizes also scored, on the first points of the same
      sequence, each below ``test_points``; P0's stability check of the
      test design.
  copula_backends : tuple of str, default=()
      The copula estimators' backends; empty to use each cell's margin
      backend.
  decompositions : tuple of str, default=("chain", "vine")
      The decompositions fitted in every cell, among :data:`DECOMPOSITIONS`;
      the simplified vine, ``"svine"``, and the recalibrated independence
      copula, ``"recal"``, only where a study names them.
  decomposition_max_d : mapping of str to int, default={}
      The largest ``d`` a decomposition is fitted at, by decomposition.
  backend_max_d : mapping of str to int, default={}
      The largest ``d`` a margin backend runs at, by backend; a backend left
      out runs at every ``d``. It only chooses the cells, so it is not part
      of the signature.
  backend_decomposition_max_d : mapping of str to mapping, default={}
      The largest ``d`` a decomposition is fitted at in one margin backend's
      cells, by backend and then decomposition; it tightens
      ``decomposition_max_d`` for that backend alone.
  n_max_d : mapping of int to int, default={}
      The largest ``d`` a sample size runs at, by ``n``; a size left out runs
      at every ``d``. It only chooses the cells, so it is not part of the
      signature.
  trainings : mapping of str to str or mapping, default={}
      The training a decomposition's mixture is fitted with, by
      decomposition, named among the runner's ``TRAININGS``: one name for
      every cell, or a table by ``d``, such as ``{"default": "folds10",
      "20": "folds20"}``, whose ``"default"`` serves every ``d`` it does
      not list. A decomposition or a ``d`` left out is fitted with its
      default training. The arm is labeled ``<decomposition>-<training>``,
      as an arm added later with that training is, and is fitted in the
      same process as the cell's other arms (:meth:`training_at`).
  outputs : mapping of str to tuple of str, default={}
      The outputs each decomposition's arm is also read as, by
      decomposition, named among the runner's ``OUTPUTS``, such as
      ``{"vine": ("onedir",)}``. Each is written from the evaluation that
      scores the arm, labeled ``<arm>-<output>`` as an output added later
      is, so it refits nothing and the arm's own rows are those a study
      without it writes.
  k_max : int, default=5
      Members of each decomposition's mixture; a chain has at most ``d!``.
      Every member's test log-densities are stored, so the mixture of the
      first ``k`` members is scored for every ``k <= k_max`` from one fit.
  independence : bool, default=True
      Score the independence copula on each cell's margins.
  references : tuple of str, default=()
      Non-ICL copula estimators, a subset of :data:`REFERENCES`, fitted in
      every unconditional cell on the transforms its ICL arms are fitted on,
      so a reference's joint score differs from theirs in the copula alone.
  sample_draws : int, default=0
      Draws timed from each arm's full mixture, at the first test
      covariate rows; 0 skips sampling. Nothing is scored from them.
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
      The forecasting setting's settings; required with that setting, and
      refused without it.
  seed_name : str, or None, default=None
      The name every seed is derived from; ``None`` for :attr:`name`. A
      study that reruns another's cells under other settings names that
      study here, so the two face the same truths and samples.
  noise_feature_seed : int, or None, default=None
      Seed of the auxiliary ``N(0, 1)`` feature every unconditional margin
      is fitted on, as :class:`~npcc.core.ConditionalMargin` describes;
      required by a study with the unconditional setting and ICL backends,
      since a tabular learner drops a constant feature and cannot be fitted
      on none, and refused by any other. Conditional cells never read it.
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
  first_rep: int = 0
  pit_folds: tuple[int, ...] = (5,)
  test_points: int = 16384
  test_prefixes: tuple[int, ...] = ()
  copula_backends: tuple[str, ...] = ()
  # The simplified vine is an ablation a study opts into, and the signature
  # hashes this list: a default naming it would add an arm to every study
  # and refuse every resume of one already running.
  decompositions: tuple[Decomposition, ...] = ("chain", "vine")
  decomposition_max_d: Mapping[str, int] = field(default_factory=dict)
  backend_max_d: Mapping[str, int] = field(default_factory=dict)
  backend_decomposition_max_d: Mapping[str, Mapping[str, int]] = field(
    default_factory=dict
  )
  n_max_d: Mapping[int, int] = field(default_factory=dict)
  trainings: Mapping[str, str | Mapping[str, str]] = field(default_factory=dict)
  outputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
  k_max: int = 5
  independence: bool = True
  references: tuple[Reference, ...] = ()
  sample_draws: int = 0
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
  seed_name: str | None = None
  noise_feature_seed: int | None = None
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
    _positive("first_rep", self.first_rep, 0)
    if self.first_rep >= self.reps:
      raise ValueError(
        f"study.first_rep must be below reps={self.reps}, or the study runs "
        f"no replicate; got {self.first_rep}"
      )
    _distinct("pit_folds", self.pit_folds)
    for folds in self.pit_folds:
      _positive("pit_folds", folds)
    _positive("test_points", self.test_points, 2)
    if self.test_prefixes:
      _distinct("test_prefixes", self.test_prefixes)
    for size in self.test_prefixes:
      if type(size) is not int or not 2 <= size < self.test_points:
        raise ValueError(
          f"study.test_prefixes must hold integers in [2, test_points="
          f"{self.test_points}); got {list(self.test_prefixes)}"
        )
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
    self._check_trainings()
    self._check_outputs()
    if self.references:
      _subset("references", self.references, REFERENCES)
      if "unconditional" not in self.settings:
        raise ValueError(
          f"study.references must be empty without the unconditional "
          f"setting, the only one they run in; got {self.references}"
        )
    _positive("sample_draws", self.sample_draws, 0)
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
    if self.seed_name is not None and (
      not self.seed_name or "/" in self.seed_name
    ):
      raise ValueError(
        f"study.seed_name must be a non-empty name without '/'; got "
        f"{self.seed_name!r}"
      )
    self._check_noise_feature_seed()
    self._check_forecasting()
    if self.reference is not None:
      self._check_reference(self.reference)
    self._freeze()

  def _freeze(self) -> None:
    """Hold each mapping, and each mapping in one, as a read-only view."""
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
    for name in ("backend_max_d", "n_max_d"):
      object.__setattr__(
        self, name, MappingProxyType(dict(getattr(self, name)))
      )
    object.__setattr__(
      self,
      "trainings",
      MappingProxyType(
        {
          g: t if isinstance(t, str) else MappingProxyType(dict(t))
          for g, t in self.trainings.items()
        }
      ),
    )
    object.__setattr__(
      self,
      "outputs",
      MappingProxyType({g: tuple(o) for g, o in self.outputs.items()}),
    )
    object.__setattr__(
      self,
      "backend_decomposition_max_d",
      MappingProxyType(
        {
          backend: MappingProxyType(dict(caps))
          for backend, caps in self.backend_decomposition_max_d.items()
        }
      ),
    )

  def _check_trainings(self) -> None:
    """Refuse a training for a decomposition the study does not fit.

    Whether the name is registered is the runner's to say, as it holds
    ``TRAININGS``; a run refuses an unregistered one before any cell.
    """
    stray = sorted(set(self.trainings) - set(self.decompositions))
    if stray:
      raise ValueError(
        f"study.trainings must be keyed by the study's decompositions "
        f"{list(self.decompositions)}; got {stray}"
      )
    for decomposition, training in self.trainings.items():
      name = f"study.trainings.{decomposition}"
      if isinstance(training, str):
        _training_name(name, training)
        continue
      if not isinstance(training, Mapping) or not training:
        raise ValueError(
          f"{name} must name a training or give one by d, such as "
          f"{{ default = 'folds10', 20 = 'folds20' }}; got {training!r}"
        )
      dims = {str(d) for d in self.dims}
      stray = sorted(set(training) - dims - {"default"})
      if stray:
        raise ValueError(
          f"{name} must be keyed by 'default' or the study's d "
          f"{list(self.dims)}; got {stray}"
        )
      for d, value in training.items():
        _training_name(f"{name}.{d}", value)

  def _check_outputs(self) -> None:
    """Refuse an output for a decomposition the study does not fit.

    Which outputs exist, and which decompositions they read, is the
    runner's to say, as it holds ``OUTPUTS``; a run refuses an unregistered
    one before any cell.
    """
    stray = sorted(set(self.outputs) - set(self.decompositions))
    if stray:
      raise ValueError(
        f"study.outputs must be keyed by the study's decompositions "
        f"{list(self.decompositions)}; got {stray}"
      )
    for decomposition, names in self.outputs.items():
      name = f"study.outputs.{decomposition}"
      if isinstance(names, str) or not isinstance(names, Sequence):
        raise TypeError(
          f"{name} must list outputs, such as ['onedir']; got {names!r}"
        )
      if not names or not all(isinstance(o, str) and o for o in names):
        raise ValueError(
          f"{name} must list one output name or more, such as ['onedir']; "
          f"got {list(names)!r}"
        )
      _distinct(name.removeprefix("study."), tuple(names))

  def training_at(self, decomposition: str, d: int) -> str | None:
    """The training a decomposition's mixture is fitted with at ``d``.

    Parameters
    ----------
    decomposition : str
        The decomposition.
    d : int
        The number of variables.

    Returns
    -------
    str, or None
        A key of the runner's ``TRAININGS``, or ``None`` for the study's
        own training.
    """
    training = self.trainings.get(decomposition)
    if training is None or isinstance(training, str):
      return training
    return training.get(str(d), training.get("default"))

  def _trainings_echo(self) -> dict[str, str | dict[str, str]]:
    """:attr:`trainings` as plain dictionaries, for the signature and echo."""
    return {
      g: t if isinstance(t, str) else dict(t) for g, t in self.trainings.items()
    }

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
            f"study.{role} must not name {TLL!r}, which is no registered "
            "backend; add it to study.references to fit the TLL vine in "
            "every unconditional cell"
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
    unknown = sorted(set(self.backend_max_d) - set(self.backends))
    if unknown:
      raise ValueError(
        f"study.backend_max_d must be keyed by the study's backends "
        f"{list(self.backends)}; got the unknown {unknown}"
      )
    for name, value in self.backend_max_d.items():
      _positive("backend_max_d", value, 2)
      if value < min(self.dims):
        raise ValueError(
          f"study.backend_max_d must leave {name!r} at least one d, so "
          f"its cap must be >= min(d) = {min(self.dims)}; got {value}; "
          "drop the backend instead"
        )
    unknown = sorted(set(self.backend_decomposition_max_d) - set(self.backends))
    if unknown:
      raise ValueError(
        f"study.backend_decomposition_max_d must be keyed by the study's "
        f"backends {list(self.backends)}; got the unknown {unknown}"
      )
    for name, caps in self.backend_decomposition_max_d.items():
      stray = sorted(set(caps) - set(DECOMPOSITIONS))
      if stray:
        raise ValueError(
          f"study.backend_decomposition_max_d.{name} must be keyed by "
          f"{list(DECOMPOSITIONS)}; got the unknown {stray}"
        )
      for value in caps.values():
        _positive("backend_decomposition_max_d", value, 2)
    unknown = sorted(set(self.n_max_d) - set(self.ns))
    if unknown:
      raise ValueError(
        f"study.n_max_d must be keyed by the study's n {list(self.ns)}; got "
        f"the unknown {unknown}"
      )
    for n, value in self.n_max_d.items():
      _positive("n_max_d", value, 2)
      if value < min(self.dims):
        raise ValueError(
          f"study.n_max_d must leave n={n} at least one d, so its cap must "
          f"be >= min(d) = {min(self.dims)}; got {value}; drop the n instead"
        )

  def _check_noise_feature_seed(self) -> None:
    """Refuse an unconditional study whose ICL margins could not be fitted."""
    seed = self.noise_feature_seed
    if seed is not None and (type(seed) is not int or seed < 0):
      raise ValueError(
        f"study.noise_feature_seed must be a nonnegative integer; got {seed!r}"
      )
    tabular = sorted(
      name for name in self.backends if "unconditional" in _serves(name)
    )
    if "unconditional" not in self.settings or not tabular:
      if seed is not None:
        raise ValueError(
          f"study.noise_feature_seed must be left out of a study without "
          f"unconditional ICL margins; got {seed}, and no unconditional "
          f"cell of {list(self.settings)} reads it"
        )
      return
    if seed is None:
      raise ValueError(
        f"study.noise_feature_seed must be set in an unconditional study "
        f"with the backends {tabular}; got None. A tabular learner drops a "
        "constant feature and cannot be fitted on none, so each "
        "unconditional margin is fitted on an auxiliary N(0, 1) feature "
        "drawn from this seed: set it, for instance noise_feature_seed = 0"
      )

  @property
  def seed_root(self) -> str:
    """The name every seed is derived from: :attr:`seed_name` or the name."""
    return self.name if self.seed_name is None else self.seed_name

  def _check_forecasting(self) -> None:
    """Refuse a forecasting study that mixes settings or misplaces a key."""
    if "forecasting" not in self.settings:
      if self.forecasting is not None:
        raise ValueError(
          "study.forecasting must be left out without the forecasting "
          f"setting; the study runs {list(self.settings)}"
        )
      return
    if self.forecasting is None:
      raise ValueError(
        "the forecasting setting needs a [study.forecasting] table with "
        "context_lengths and test_steps"
      )
    if len(self.settings) > 1:
      raise ValueError(
        f"study.settings must be ['forecasting'] alone in a forecasting "
        f"study; got {list(self.settings)}. Its DGPs are series, which no "
        "other setting draws: run the others from a study of their own."
      )
    if self.pit_folds != (PIT_FOLDS,):
      raise ValueError(
        f"study.pit_folds must be left at [{PIT_FOLDS}] in a forecasting "
        f"study; got {list(self.pit_folds)}. A forecaster reads every "
        "pseudo-observation prequentially, never cross-fitted."
      )
    for name, kwargs in self.backend_kwargs.items():
      set_here = sorted({"context_length", "history_columns"} & set(kwargs))
      if set_here:
        raise ValueError(
          f"study.backend_kwargs.{name} must not set {set_here}: the "
          "context length is the forecasting.context_lengths axis and the "
          "past-only columns follow forecasting.history"
        )

  def _check_reference(self, arm: ReferenceArm) -> None:
    """Refuse a reference arm the study does not run."""
    decompositions = (
      *self.decompositions,
      *(("independence",) if self.independence else ()),
    )
    if arm.backend not in self.backends or (
      arm.decomposition not in decompositions
    ):
      raise ValueError(
        f"study.reference must name an arm the study runs: a backend among "
        f"{list(self.backends)} and a decomposition among "
        f"{list(decompositions)}; got {arm}"
      )
    if arm.copula_backend == TLL and (
      TLL not in self.references
      or arm.decomposition != "vine"
      or "unconditional" not in _serves(arm.backend)
    ):
      raise ValueError(
        f"study.reference must name the copula backend {TLL!r} only as a "
        "vine on an unconditional backend's margins, with 'tll' among "
        f"study.references; got {arm} and references "
        f"{list(self.references)}"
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
    spec = self.forecasting
    if spec is None:
      if arm.context_length is not None or arm.native_levels is not None:
        raise ValueError(
          "study.reference.context_length and native_levels must be left "
          f"out without the forecasting setting; got {arm}"
        )
      return
    if (
      arm.context_length is not None
      and arm.context_length not in spec.context_lengths
    ):
      raise ValueError(
        f"study.reference.context_length must be one of "
        f"{list(spec.context_lengths)}; got {arm.context_length}"
      )
    labels = [levels_label(v) for v in spec.native_levels]
    if arm.native_levels is not None and arm.native_levels not in labels:
      raise ValueError(
        f"study.reference.native_levels must be one of {labels}; got "
        f"{arm.native_levels!r}"
      )

  def backends_at(self, d: int) -> tuple[str, ...]:
    """The margin backends run at dimension ``d``.

    Parameters
    ----------
    d : int
        The number of variables.

    Returns
    -------
    tuple of str
        :attr:`backends` without those whose :attr:`backend_max_d` is below
        ``d``.
    """
    return tuple(b for b in self.backends if d <= self.backend_max_d.get(b, d))

  def decompositions_at(
    self, d: int, backend: str | None = None
  ) -> tuple[Decomposition, ...]:
    """The decompositions fitted at dimension ``d``.

    Parameters
    ----------
    d : int
        The number of variables.
    backend : str, or None, default=None
        The cell's margin backend, whose
        :attr:`backend_decomposition_max_d` caps apply too.

    Returns
    -------
    tuple of str
        :attr:`decompositions` without those whose
        :attr:`decomposition_max_d`, or ``backend``'s own cap, is below
        ``d``.
    """
    caps = self.backend_decomposition_max_d.get(backend or "", {})
    return tuple(
      g
      for g in self.decompositions
      if d <= self.decomposition_max_d.get(g, d) and d <= caps.get(g, d)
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

  def test_sizes(self) -> tuple[int, ...]:
    """Every test size a cell is scored at, ascending.

    Returns
    -------
    tuple of int
        :attr:`test_prefixes` and :attr:`test_points`.
    """
    return tuple(sorted({*self.test_prefixes, self.test_points}))

  def cells(self, reps: Collection[int] | None = None) -> list[Cell]:
    """Every cell of the study, in a fixed order.

    Parameters
    ----------
    reps : collection of int, or None, default=None
        The replicates to keep, each in ``range(first_rep, reps)``; ``None``
        keeps them all. The kept cells are in the same order, so a study split by
        replicate computes each cell exactly once between its parts.

    Returns
    -------
    list of Cell
        The product of the axes, keeping each backend only in the settings
        it serves and up to its :attr:`backend_max_d`, replicate-major:
        every cell of a replicate comes before any of the next one.

    Raises
    ------
    ValueError
        If ``reps`` names a replicate outside ``range(first_rep, reps)``.
    """
    if reps is None:
      return self._all_cells()
    keep = set(reps)
    outside = sorted(keep - set(self._reps()))
    if outside:
      span = f"{self.first_rep}, " if self.first_rep else ""
      raise ValueError(
        f"reps must be in range({span}{self.reps}) for study {self.name!r}; "
        f"got {outside}"
      )
    return [c for c in self._all_cells() if c.rep in keep]

  def _all_cells(self) -> list[Cell]:
    """Every cell of the study, in the order :meth:`cells` documents."""
    if self.forecasting is not None:
      return self._forecasting_cells(self.forecasting)
    grid = [
      (setting, dgp, d, n, backend, folds)
      for setting in self.settings
      for dgp in self.dgps
      for d in self.dims
      for n in self.ns
      if d <= self.n_max_d.get(n, d)
      for backend in self.backends_at(d)
      if setting in _serves(backend)
      for folds in self.pit_folds
    ]
    for backend, n in sorted({(g[4], g[3]) for g in grid}):
      _warn_outside_range(backend, n)
    return [Cell(*point, rep) for rep in self._reps() for point in grid]

  def _reps(self) -> range:
    """The replicates the study runs, from :attr:`first_rep` on."""
    return range(self.first_rep, self.reps)

  def _forecasting_cells(self, spec: ForecastingSpec) -> list[Cell]:
    """The forecasting study's cells, the product of its axes, by replicate."""
    return [
      Cell(
        "forecasting",
        dgp,
        d,
        n,
        backend,
        PIT_FOLDS,
        rep,
        context_length=length,
        native_levels=levels,
      )
      for rep in self._reps()
      for dgp in self.dgps
      for d in self.dims
      for n in self.ns
      if d <= self.n_max_d.get(n, d)
      for backend in self.backends_at(d)
      for length in spec.context_lengths
      for levels in spec.native_levels
    ]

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
    elif copula is None:
      copula = arm.backend
    # Neither the independence copula nor the TLL vine is a mixture.
    k = 1 if copula in ("none", TLL) else arm.k
    spec = self.forecasting
    length, levels = arm.context_length, arm.native_levels
    if spec is not None:
      length = spec.context_lengths[0] if length is None else length
      if levels is None:
        levels = levels_label(spec.native_levels[0])
    return ReferenceArm(
      backend=arm.backend,
      decomposition=arm.decomposition,
      copula_backend=copula,
      k=self.k_max if k is None else k,
      pit_folds=self.pit_folds[0] if arm.pit_folds is None else arm.pit_folds,
      context_length=length,
      native_levels=levels,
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
      "test_points": self.test_points,
      "test_prefixes": sorted(self.test_prefixes),
      "copula_backends": list(self.copula_backends),
      "decompositions": list(self.decompositions),
      "decomposition_max_d": dict(self.decomposition_max_d),
      "k_max": self.k_max,
      "independence": self.independence,
      "sample_draws": self.sample_draws,
      "margin_transform": self.margin_transform,
      "copula_transform": self.copula_transform,
      "feature_transform": self.feature_transform,
      "eps": self.eps,
      "backend_kwargs": {k: dict(v) for k, v in self.backend_kwargs.items()},
      "forecasting": (
        None
        if self.forecasting is None
        else {
          "test_steps": self.forecasting.test_steps,
          "history": self.forecasting.history,
        }
      ),
    }
    # Each enters only when set, so a study that leaves them out keeps the
    # signature its checkpoints were written under.
    if self.seed_root != self.name:
      payload["seed_name"] = self.seed_root
    if self.noise_feature_seed is not None:
      payload["noise_feature_seed"] = self.noise_feature_seed
    if self.backend_decomposition_max_d:
      payload["backend_decomposition_max_d"] = {
        k: dict(v) for k, v in self.backend_decomposition_max_d.items()
      }
    if self.trainings:
      payload["trainings"] = self._trainings_echo()
    if self.outputs:
      payload["outputs"] = {g: list(o) for g, o in self.outputs.items()}
    return _digest(payload)

  def _forecasting_echo(self) -> dict[str, object] | None:
    if self.forecasting is None:
      return None
    return {
      "context_lengths": list(self.forecasting.context_lengths),
      "test_steps": self.forecasting.test_steps,
      "history": self.forecasting.history,
      "native_levels": [
        None if v is None else list(v) for v in self.forecasting.native_levels
      ],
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
      "first_rep": self.first_rep,
      "backends": list(self.backends),
      "pit_folds": list(self.pit_folds),
      "test_points": self.test_points,
      "test_prefixes": sorted(self.test_prefixes),
      "copula_backends": list(self.copula_backends),
      "decompositions": list(self.decompositions),
      "decomposition_max_d": dict(self.decomposition_max_d),
      "backend_max_d": dict(self.backend_max_d),
      "backend_decomposition_max_d": {
        k: dict(v) for k, v in self.backend_decomposition_max_d.items()
      },
      "n_max_d": {str(n): d for n, d in self.n_max_d.items()},
      "trainings": self._trainings_echo(),
      "outputs": {g: list(o) for g, o in self.outputs.items()},
      "k_max": self.k_max,
      "independence": self.independence,
      "references": list(self.references),
      "sample_draws": self.sample_draws,
      "reference": None if reference is None else vars(reference),
      "margin_transform": self.margin_transform,
      "copula_transform": self.copula_transform,
      "feature_transform": self.feature_transform,
      "eps": self.eps,
      "batch_size": self.batch_size,
      "backend_kwargs": {k: dict(v) for k, v in self.backend_kwargs.items()},
      "dgps": [
        {
          "label": g.label,
          "key": g.key,
          "seed_key": g.seed_key,
          **g.canonical_dict(),
        }
        for g in self.dgps
      ],
      "forecasting": self._forecasting_echo(),
      "seed_name": self.seed_root,
      "noise_feature_seed": self.noise_feature_seed,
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
  "references": "references",
  "test_prefixes": "test_prefixes",
}
_SCALAR_KEYS: tuple[str, ...] = (
  "name",
  "reps",
  "first_rep",
  "test_points",
  "k_max",
  "independence",
  "sample_draws",
  "margin_transform",
  "copula_transform",
  "feature_transform",
  "eps",
  "batch_size",
  "seed_name",
  "noise_feature_seed",
)
_TABLE_KEYS: tuple[str, ...] = (
  "dgps",
  "forecasting",
  "backend_kwargs",
  "decomposition_max_d",
  "backend_max_d",
  "backend_decomposition_max_d",
  "n_max_d",
  "trainings",
  "outputs",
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


def _training_name(name: str, value: object) -> None:
  """Refuse a training that is not a name, such as ``folds10``."""
  if not isinstance(value, str) or not value.isalnum():
    raise ValueError(
      f"{name} must name a training, such as 'folds10'; got {value!r}"
    )


def _n_keyed(table: Mapping[str, Any], name: str) -> dict[int, int]:
  """A TOML table keyed by sample sizes, which TOML spells as strings."""
  out: dict[int, int] = {}
  for key, value in table.items():
    if not key.isdigit():
      raise ValueError(f"{name} must be keyed by sample sizes; got {key!r}")
    out[int(key)] = value
  return out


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


def _parse_dgp(entry: object, *, nested: bool = False) -> DgpSpec:
  """One ``[[study.dgps]]`` table, or its ``seeds_from`` table."""
  name = "study.dgps.seeds_from" if nested else "study.dgps entry"
  table = _table(entry, name)
  known = ("label", "kind", "params", "unconditional_params")
  _refuse_unknown(name, table, known if nested else (*known, "seeds_from"))
  try:
    return DgpSpec(
      label=str(table["label"]),
      kind=str(table["kind"]),
      params=_table(table.get("params", {}), "study.dgps.params"),
      unconditional_params=_table(
        table.get("unconditional_params", {}),
        "study.dgps.unconditional_params",
      ),
      seeds_from=(
        _parse_dgp(table["seeds_from"], nested=True)
        if "seeds_from" in table
        else None
      ),
    )
  except KeyError as exc:
    raise ValueError(f"{name} is missing the key {exc}") from exc


def _parse_forecasting(value: object) -> ForecastingSpec:
  """The ``[study.forecasting]`` table."""
  table = _table(value, "study.forecasting")
  known = ("context_lengths", "test_steps", "history", "native_levels")
  _refuse_unknown("study.forecasting", table, known)
  levels: list[tuple[float, ...] | None] = []
  for entry in table.get("native_levels", ["native"]):
    if isinstance(entry, str) and entry in NATIVE_LEVEL_PRESETS:
      levels.append(NATIVE_LEVEL_PRESETS[entry])
    elif isinstance(entry, list):
      levels.append(tuple(cast("list[float]", entry)))
    else:
      raise ValueError(
        "study.forecasting.native_levels must hold presets among "
        f"{list(NATIVE_LEVEL_PRESETS)} or lists of levels; got {entry!r}"
      )
  try:
    return ForecastingSpec(
      context_lengths=tuple(table["context_lengths"]),
      test_steps=table["test_steps"],
      history=table.get("history", "pit"),
      native_levels=tuple(levels),
    )
  except KeyError as exc:
    raise ValueError(f"study.forecasting is missing the key {exc}") from exc


def _parse_reference(value: object) -> ReferenceArm:
  """The ``[study.reference]`` table."""
  table = _table(value, "study.reference")
  known = (
    "backend",
    "decomposition",
    "copula_backend",
    "k",
    "pit_folds",
    "context_length",
    "native_levels",
  )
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
  fields["backend_max_d"] = dict(
    _table(study.get("backend_max_d", {}), "study.backend_max_d")
  )
  caps = _table(
    study.get("backend_decomposition_max_d", {}),
    "study.backend_decomposition_max_d",
  )
  fields["backend_decomposition_max_d"] = {
    name: dict(_table(v, f"study.backend_decomposition_max_d.{name}"))
    for name, v in caps.items()
  }
  fields["n_max_d"] = _n_keyed(
    _table(study.get("n_max_d", {}), "study.n_max_d"), "study.n_max_d"
  )
  fields["trainings"] = {
    g: t if isinstance(t, str) else dict(_table(t, f"study.trainings.{g}"))
    for g, t in _table(study.get("trainings", {}), "study.trainings").items()
  }
  fields["outputs"] = dict(_table(study.get("outputs", {}), "study.outputs"))
  if "forecasting" in study:
    fields["forecasting"] = _parse_forecasting(study["forecasting"])
  if "reference" in study:
    fields["reference"] = _parse_reference(study["reference"])
  fields["device"] = run.get("device")
  return StudyConfig(**fields)
