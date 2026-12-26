"""The study configuration: what a TOML file may say, and what it refuses."""

from __future__ import annotations

import pickle
import random
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from npcc.core import UnknownBackendError
from npcc.experiments.study.config import (
  DgpSpec,
  ReferenceArm,
  StudyConfig,
  load_study,
  native_table_config,
)
from npcc.experiments.study.runner import (
  cell_seeds,
  check_trainings,
  member_seed,
  mixture_arms,
)

_ROOT = Path(__file__).resolve().parents[2]

_BASE = """
[study]
name = "unit"
settings = ["unconditional", "iid"]
d = [3, 5]
n = [100]
reps = 2
backends = ["normal-quantile"]
noise_feature_seed = 0
{extra}

[[study.dgps]]
label = "a"
kind = "vine"
unconditional_params = {{ fixed_x = {{ x1 = 0.5 }} }}
"""


def _write(tmp_path: Path, extra: str = "", text: str | None = None) -> Path:
  path = tmp_path / "study.toml"
  path.write_text(_BASE.format(extra=extra) if text is None else text)
  return path


def test_a_minimal_study_takes_the_documented_defaults(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """Left-out keys must take the plan's defaults, written once on the fields.

  A default that drifted from the plan -- the number of members, the
  folds, the test design -- would change every cell without a config saying
  so.
  """
  config = load_study(_write(tmp_path))
  assert config.k_max == 5
  assert config.pit_folds == (5,)
  assert (config.test_points, config.test_prefixes) == (2**14, ())
  assert config.sample_draws == 0
  assert config.decompositions == ("chain", "vine")
  assert config.copula_transform == "probit"
  assert config.independence is True
  cells = config.cells()
  assert len(cells) == 2 * 2 * 2
  assert len({c.key for c in cells}) == len(cells)


@pytest.mark.parametrize(
  ("extra", "match"),
  [
    ('colour = "red"', "unknown"),
    ('metrics = ["kl"]', "unknown"),
    ('decompositions = ["tree"]', "unknown"),
    ("pit_folds = [0]", "pit_folds"),
    ("k_max = 0", "k_max"),
    ("test_prefixes = [16384]", "test_prefixes"),
    ("test_prefixes = [8, 8]", "test_prefixes"),
    ("sample_draws = -1", "sample_draws"),
    ('margin_transform = "tanh"', "margin_transform"),
    ("backend_kwargs = { tabicl = {} }", "backends the study uses"),
    ("decomposition_max_d = { tree = 3 }", "decomposition_max_d"),
  ],
)
def test_an_unknown_or_out_of_range_key_is_refused(
  register_hermetic_backends: None, tmp_path: Path, extra: str, match: str
) -> None:
  """A key the loader does not know, or cannot honor, must fail at load.

  Ignoring it would run hours of cells without the setting the config asked
  for.
  """
  with pytest.raises(ValueError, match=match):
    load_study(_write(tmp_path, extra))


def test_an_unknown_backend_is_refused(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A misspelled backend must fail at load, not in the first cell."""
  text = _BASE.format(extra="").replace("normal-quantile", "normal-quantil")
  with pytest.raises(UnknownBackendError):
    load_study(_write(tmp_path, text=text))


def test_a_backend_no_setting_serves_is_refused(
  register_hermetic_backends: None,
  register_ar_forecaster: None,
  tmp_path: Path,
) -> None:
  """A forecaster in a study without forecasting would form no cell.

  Dropping it silently would leave a requested backend out of every table.
  """
  text = _BASE.format(extra="").replace(
    '"normal-quantile"', '"normal-quantile", "ar-forecaster"'
  )
  with pytest.raises(ValueError, match="none of which the study runs"):
    load_study(_write(tmp_path, text=text))


_FORECASTING = """
[study]
name = "series"
settings = ["forecasting"]
d = [3]
n = [100]
reps = 2
backends = ["ar-forecaster"]
{extra}

[study.forecasting]
context_lengths = [32, 64]
test_steps = 20
{table}

[[study.dgps]]
label = "s"
kind = "seasonal"
"""


def _forecasting(tmp_path: Path, extra: str = "", table: str = "") -> Path:
  return _write(tmp_path, text=_FORECASTING.format(extra=extra, table=table))


def test_a_forecasting_study_crosses_its_own_axes(
  register_ar_forecaster: None, tmp_path: Path
) -> None:
  """Context lengths and read-outs are axes; fold counts are not.

  A forecaster reads every pseudo-observation prequentially, so a fold
  axis would only run each cell twice under two names.
  """
  config = load_study(_forecasting(tmp_path))
  cells = config.cells()
  assert len(cells) == 2 * 2
  assert {c.context_length for c in cells} == {32, 64}
  assert {c.pit_folds for c in cells} == {5}
  assert len({c.key for c in cells}) == len(cells)
  assert all("__L" in c.key and "__native__" in c.key for c in cells)


@pytest.mark.parametrize(
  ("extra", "table", "match"),
  [
    ("pit_folds = [1]", "", "pit_folds"),
    (
      'backend_kwargs = { "ar-forecaster" = { context_length = 8 } }',
      "",
      "context_length",
    ),
    ("", 'history = "y"', "history"),
    ("", "native_levels = [[0.5]]", "native_levels"),
    ("", 'native_levels = ["native", "native"]', "native_levels"),
    ("", 'native_levels = ["timesfm"]', "presets"),
    ("", "quantile_levels = 21", "unknown"),
    ("noise_feature_seed = 0", "", "noise_feature_seed"),
  ],
  ids=[
    "folds",
    "window",
    "history",
    "one-level",
    "repeated",
    "no-preset",
    "unknown",
    "feature-seed",
  ],
)
def test_a_forecasting_key_the_runner_cannot_honor_is_refused(
  register_ar_forecaster: None,
  tmp_path: Path,
  extra: str,
  table: str,
  match: str,
) -> None:
  """A forecasting key the runner would ignore or override must fail at load.

  A context length in the backend settings would be overwritten by the
  axis, a fold count would not be honored by a forecaster, and a feature
  seed would be refused by every forecaster at its first fit.
  """
  with pytest.raises(ValueError, match=match):
    load_study(_forecasting(tmp_path, extra, table))


def test_forecasting_runs_in_a_study_of_its_own(
  register_hermetic_backends: None,
  register_ar_forecaster: None,
  tmp_path: Path,
) -> None:
  """Forecasting must be a study's only setting, and its table needs it.

  Mixed with another setting, a study's DGPs would be drawn as series and
  as i.i.d. truths at once; a forecasting table in a study without the
  setting would be dropped silently.
  """
  mixed = _FORECASTING.format(extra="", table="").replace(
    '"ar-forecaster"', '"ar-forecaster", "normal-quantile"'
  )
  mixed = mixed.replace('["forecasting"]', '["iid", "forecasting"]')
  with pytest.raises(ValueError, match="alone"):
    load_study(_write(tmp_path, text=mixed))
  stray = _BASE.format(
    extra="[study.forecasting]\ncontext_lengths = [32]\ntest_steps = 20"
  )
  with pytest.raises(ValueError, match="left out"):
    load_study(_write(tmp_path, text=stray))


def test_native_level_read_outs_are_named_axes(
  register_ar_forecaster: None, tmp_path: Path
) -> None:
  """Each read-out must be its own cell, named by its preset or its size.

  Two read-outs under one name would share a cell directory, and the second
  would resume on the first's results.
  """
  table = "native_levels = ['native', 'timesfm9', [0.1, 0.5, 0.9]]"
  config = load_study(_forecasting(tmp_path, table=table))
  labels = {c.key.split("__")[-2] for c in config.cells()}
  assert labels == {"native", "timesfm9", "q3"}
  subset = next(
    c.native_levels for c in config.cells() if c.key.endswith("q3__r0")
  )
  assert native_table_config(subset).native_levels == (0.1, 0.5, 0.9)


def test_a_reference_arm_the_study_does_not_run_is_refused(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A summary against a missing arm would have nothing to pair with."""
  extra = '[study.reference]\nbackend = "tabicl"\ndecomposition = "vine"'
  with pytest.raises(ValueError, match="study.reference"):
    load_study(_write(tmp_path, extra))


def test_a_grown_axis_keeps_the_signature(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """Adding an ``n`` or a replicate must keep every finished cell resumable.

  The axes choose which cells run, not what a cell computes; folding them
  into the signature would refuse every resume of a grown grid.
  """
  config = load_study(_write(tmp_path))
  grown = replace(config, ns=(100, 200), reps=4)
  assert grown.signature(1) == config.signature(1)
  assert replace(config, k_max=4).signature(1) != config.signature(1)
  assert {c.key for c in config.cells()} <= {c.key for c in grown.cells()}


def test_a_backend_stops_at_its_largest_d() -> None:
  """A capped backend must form no cell above its cap, and resume as before.

  S1 runs TabICL and Nori at d <= 10 only; a cap that formed their d = 20
  cells anyway would spend the budget on cells the design leaves out, and
  one that entered the signature would refuse the resume of a run whose
  cap was set after it started.
  """
  capped = StudyConfig(
    name="cap",
    settings=("iid",),
    dims=(5, 20),
    ns=(100,),
    reps=2,
    backends=("tabpfn-quantiles", "tabicl"),
    dgps=(DgpSpec("a", "A"),),
    backend_max_d={"tabicl": 10},
  )
  assert capped.backends_at(20) == ("tabpfn-quantiles",)
  assert [(c.rep, c.d, c.backend) for c in capped.cells()] == [
    (rep, d, backend)
    for rep in (0, 1)
    for d, backend in ((5, "tabpfn-quantiles"), (5, "tabicl"))
    + ((20, "tabpfn-quantiles"),)
  ]
  uncapped = replace(capped, backend_max_d={})
  assert capped.signature(0) == uncapped.signature(0)
  with pytest.raises(ValueError, match="keyed by the study's backends"):
    replace(capped, backend_max_d={"nori": 10})
  with pytest.raises(ValueError, match="at least one d"):
    replace(capped, backend_max_d={"tabicl": 4})


def test_a_decomposition_stops_at_its_largest_d(
  register_hermetic_backends: None,
) -> None:
  """A vine capped at a dimension must not be fitted above it.

  The cost study runs the chain further than the vine; fitting the vine
  there would spend most of the budget on cells the plan leaves out.
  """
  config = StudyConfig(
    name="cap",
    settings=("iid",),
    dims=(5, 50),
    ns=(100,),
    reps=1,
    backends=("normal-quantile",),
    dgps=(DgpSpec("a", "A"),),
    decomposition_max_d={"vine": 20},
  )
  assert config.decompositions_at(5) == ("chain", "vine")
  assert config.decompositions_at(50) == ("chain",)


def _capped(**changes: object) -> StudyConfig:
  base = StudyConfig(
    name="cap",
    settings=("iid",),
    dims=(5, 10, 20),
    ns=(500, 1000),
    reps=1,
    backends=("tabpfn-quantiles", "tabicl"),
    dgps=(DgpSpec("a", "A"),),
  )
  return replace(base, **changes)


def test_a_study_and_its_cells_reach_a_worker_process_whole() -> None:
  """A study and its cells must pickle, and load equal and still read-only.

  A process pool pickles what it sends to a worker, and a read-only mapping
  view refuses pickle, so ``--workers`` above one with a ``--config``
  failed before any cell. A load that left the mappings writable, or lost
  a nested one, would let a worker run a study other than the one the
  parent hashed into the signature.
  """
  config = _capped(
    dgps=(DgpSpec("a", "A", unconditional_params={"fixed_x": {"x1": 0.5}}),),
    decomposition_max_d={"vine": 20},
    backend_decomposition_max_d={"tabicl": {"vine": 10}},
    n_max_d={500: 10},
    trainings={"vine": {"default": "folds10", "20": "folds20"}},
  )
  again = pickle.loads(pickle.dumps(config))
  assert again == config
  assert again.signature(317) == config.signature(317)
  assert pickle.loads(pickle.dumps(config.cells())) == config.cells()
  trainings = again.trainings["vine"]
  assert not isinstance(trainings, str)
  for mapping in (
    again.decomposition_max_d,
    again.backend_decomposition_max_d,
    again.backend_decomposition_max_d["tabicl"],
    again.n_max_d,
    again.trainings,
    trainings,
    again.dgps[0].unconditional_params,
  ):
    assert isinstance(mapping, MappingProxyType)


def test_a_backends_own_decomposition_cap_drops_that_backends_vine_alone() -> (
  None
):
  """A vine capped for one backend must stop there and nowhere else.

  The cost study fits TabICL's vine to d = 10 and TabPFN's to d = 20; a cap
  that reached the other backend, or the chain, would drop cells the plan
  times. Set, it is part of what a cell computes and enters the signature;
  left out, it must not, or every finished study would refuse its resume.
  """
  config = _capped(backend_decomposition_max_d={"tabicl": {"vine": 10}})
  assert config.decompositions_at(20, "tabicl") == ("chain",)
  assert config.decompositions_at(10, "tabicl") == ("chain", "vine")
  assert config.decompositions_at(20, "tabpfn-quantiles") == ("chain", "vine")
  assert config.decompositions_at(20) == ("chain", "vine")
  both = replace(config, decomposition_max_d={"vine": 5})
  assert both.decompositions_at(10, "tabpfn-quantiles") == ("chain",)
  plain = _capped()
  assert config.signature(0) != plain.signature(0)
  assert replace(config, backend_decomposition_max_d={}).signature(
    0
  ) == plain.signature(0)
  with pytest.raises(ValueError, match="keyed by the study's backends"):
    _capped(backend_decomposition_max_d={"nori": {"vine": 10}})
  with pytest.raises(ValueError, match="keyed by"):
    _capped(backend_decomposition_max_d={"tabicl": {"tree": 10}})


def test_a_sample_sizes_cap_forms_no_cell_above_it_and_keeps_the_signature() -> (
  None
):
  """An ``n`` capped at a dimension must form no cell above it.

  The cost study runs n = 500 and 2000 at d <= 10 only; a cap that formed
  their larger cells would spend the budget on cells the plan leaves out.
  It chooses cells, as ``backend_max_d`` does, so it must stay out of the
  signature.
  """
  config = _capped(n_max_d={500: 10})
  assert sorted({(c.d, c.n) for c in config.cells()}) == [
    (5, 500),
    (5, 1000),
    (10, 500),
    (10, 1000),
    (20, 1000),
  ]
  assert config.signature(0) == _capped().signature(0)
  with pytest.raises(ValueError, match="keyed by the study's n"):
    _capped(n_max_d={2000: 10})
  with pytest.raises(ValueError, match="at least one d"):
    _capped(n_max_d={500: 4})


def test_a_training_names_a_decomposition_and_enters_the_signature_when_set(
  tmp_path: Path, register_hermetic_backends: None
) -> None:
  """A decomposition's training must be read, checked, and hashed when set.

  A cell whose vine is fitted with ten folds computes another arm than one
  fitted with five, so a run must not resume the other's cells; and a study
  that sets none must keep the signature its checkpoints were written under.
  """
  plain = load_study(_write(tmp_path))
  trained = load_study(_write(tmp_path, 'trainings = { vine = "folds10" }'))
  assert dict(trained.trainings) == {"vine": "folds10"}
  assert plain.trainings == {}
  assert trained.signature(1) != plain.signature(1)
  with pytest.raises(ValueError, match="keyed by the study's decompositions"):
    replace(plain, decompositions=("chain",), trainings={"vine": "folds10"})
  with pytest.raises(ValueError, match="must name a training"):
    replace(plain, trainings={"vine": "ten folds"})


def test_a_training_by_d_serves_its_d_and_its_default_the_rest(
  tmp_path: Path, register_hermetic_backends: None
) -> None:
  """A training given by ``d`` must reach that ``d`` and no other.

  S5 fits the vine with twenty folds at d = 20 and ten below; a lookup that
  served the default at d = 20, or twenty folds at d = 5, would time a
  vine the accuracy studies never scored at that ``d``. A ``d`` key the
  study does not run is a typo that would silently fall back to the
  default, so it is refused.
  """
  extra = 'trainings = { vine = { default = "folds10", 5 = "folds20" } }'
  config = load_study(_write(tmp_path, extra))
  assert config.training_at("vine", 5) == "folds20"
  assert config.training_at("vine", 3) == "folds10"
  assert config.training_at("chain", 5) is None
  plain = load_study(_write(tmp_path, 'trainings = { vine = "folds10" }'))
  assert config.signature(1) != plain.signature(1)
  bare = replace(config, trainings={"vine": {"5": "folds20"}})
  assert bare.training_at("vine", 3) is None
  with pytest.raises(ValueError, match="keyed by 'default' or the study's d"):
    replace(config, trainings={"vine": {"20": "folds20"}})
  with pytest.raises(ValueError, match="must name a training"):
    replace(config, trainings={"vine": {"default": "ten folds"}})
  with pytest.raises(ValueError, match="give one by d"):
    replace(config, trainings={"vine": {}})


def test_an_output_is_read_off_its_arm_and_refused_where_none_is_read(
  tmp_path: Path, register_hermetic_backends: None
) -> None:
  """A study's output must follow its arm, and only an arm that can give it.

  S5 writes the vine's one-direction density from the evaluation that
  scores the vine. An output listed apart from its arm would be a second
  fit; one asked of the chain, or ``refit``, which only a rebuild writes,
  would fail in the first cell, hours into a run, so both are refused
  before any. A study with outputs computes other cells, so its signature
  must differ from the same study's without them.
  """
  extra = 'outputs = { vine = ["onedir"] }'
  config = load_study(_write(tmp_path, extra))
  assert config.outputs == {"vine": ("onedir",)}
  check_trainings(config)
  cell = config.cells()[0]
  labels = [a.label for a in mixture_arms(config, cell)]
  assert labels == ["chain", "vine", "vine-onedir"]
  plain = load_study(_write(tmp_path))
  assert config.signature(1) != plain.signature(1)
  with pytest.raises(ValueError, match="keyed by the study's decompositions"):
    replace(plain, decompositions=("chain",), outputs={"vine": ("onedir",)})
  with pytest.raises(TypeError, match="must list outputs"):
    load_study(_write(tmp_path, 'outputs = { vine = "onedir" }'))
  with pytest.raises(ValueError, match="one output name or more"):
    replace(plain, outputs={"vine": ()})
  with pytest.raises(ValueError, match="must not repeat"):
    replace(plain, outputs={"vine": ("onedir", "onedir")})
  with pytest.raises(ValueError, match="must not name the refit output"):
    check_trainings(replace(plain, outputs={"vine": ("refit",)}))
  with pytest.raises(ValueError, match="output reads a vine"):
    check_trainings(replace(plain, outputs={"chain": ("onedir",)}))
  with pytest.raises(ValueError, match="output must be one of"):
    check_trainings(replace(plain, outputs={"vine": ("twodir",)}))


def test_s5_runs_the_plans_grid() -> None:
  """S5 must time the cells the plan budgets, and those alone.

  The plan: TabPFN's chain to d = 50 and vine to d = 20; TabICL's and Nori's
  chain to d = 20 and vine to d = 10; n = 1000 everywhere and n = 500 and
  2000 at d <= 10; 2^13 test points; the vine with its adopted training,
  twenty folds at d = 20 and ten below, and its one-direction density read
  off the same fit. A grid wider than that would overrun the GPU-hours
  accepted for it, and a narrower one would leave a figure's point
  unmeasured; a vine fitted under another label, or its output from a
  second fit, would time an estimator the accuracy studies never scored.
  """
  config = load_study(_ROOT / "configs" / "study_s5.toml")
  assert config.test_points == 2**13
  assert config.training_at("vine", 20) == "folds20"
  assert config.training_at("vine", 10) == "folds10"
  assert config.training_at("chain", 20) is None
  chain_max = {"tabpfn-quantiles": 50, "tabicl": 20, "nori": 20}
  vine_max = {"tabpfn-quantiles": 20, "tabicl": 10, "nori": 10}
  expected = {
    (backend, d, n)
    for backend, top in chain_max.items()
    for d in (5, 10, 20, 50)
    if d <= top
    for n in ((500, 1000, 2000) if d <= 10 else (1000,))
  }
  cells = config.cells()
  assert {(c.backend, c.d, c.n) for c in cells} == expected
  assert len(cells) == len(expected) == 22
  for cell in cells:
    vine = ("vine",) if cell.d <= vine_max[cell.backend] else ()
    assert config.decompositions_at(cell.d, cell.backend) == ("chain", *vine)
    trained = "folds20" if cell.d == 20 else "folds10"
    labels = [f"vine-{trained}", f"vine-{trained}-onedir"] if vine else []
    assert [a.label for a in mixture_arms(config, cell)] == ["chain", *labels]


def test_the_tll_reference_is_an_arm_not_a_cell(
  register_hermetic_backends: None,
) -> None:
  """The TLL reference must add no cell, only an arm to each backend's.

  A cell of its own would fit margins of its own, so its joint score would
  differ from the ICL arms' in the margins as well as the copula. As a
  summaries' reference it is one vine, not a mixture, and it is refused in a
  study that does not fit it.
  """
  base = StudyConfig(
    name="tll",
    settings=("unconditional", "iid"),
    dims=(5,),
    ns=(500,),
    reps=3,
    backends=("normal-quantile",),
    dgps=(DgpSpec("a", "A"),),
    pit_folds=(1, 5),
    noise_feature_seed=0,
  )
  with_tll = replace(base, references=("tll",))
  assert with_tll.cells() == base.cells()
  arm = ReferenceArm("normal-quantile", "vine", copula_backend="tll")
  resolved = replace(with_tll, reference=arm).resolved_reference()
  assert resolved == ReferenceArm(
    "normal-quantile", "vine", copula_backend="tll", k=1, pit_folds=1
  )
  with pytest.raises(ValueError, match="copula backend 'tll'"):
    replace(base, reference=arm)


@pytest.mark.parametrize(
  "path",
  # The new runner's configs; the older study_*.toml belong to other runners.
  [
    _ROOT / "configs" / f"study_{name}.toml"
    for name in (
      "example",
      "p0",
      "s1",
      "s1_d20",
      "s1_d20_rep0",
      "s1_tabicl",
      "s1_tabpfn_nori",
      "s2",
      "s2_tabicl",
      "s2_tabpfn_nori",
      "s3",
      "s3_d3",
      "s3_smoke",
      "s4_k",
      "s4_pit",
      "s4_pit5",
      "s4_svine",
      "s4d",
      "s5",
    )
  ],
  ids=lambda p: p.stem,
)
def test_every_shipped_study_config_loads(path: Path) -> None:
  """A shipped config that fails to load would fail its run at once."""
  config = load_study(path)
  assert config.cells()


def test_the_s3_configs_pair_their_cells() -> None:
  """S3's d = 3 config and S3b must reuse S3's seeds and cells.

  The d = 3 run is resumed by the full one only if its cells and signature
  are S3's; S3b pairs with S3's 99-level arm only if it draws S3's series.
  Both S3 configs compare every arm with one reference, TimesFM's vine at
  the longer window, or their summaries would disagree.
  """
  root = _ROOT / "configs"
  s3 = load_study(root / "study_s3.toml")
  d3 = load_study(root / "study_s3_d3.toml")
  assert d3.signature(0) == s3.signature(0)
  assert {c.key for c in d3.cells()} <= {c.key for c in s3.cells()}
  for config in (s3, d3):
    reference = config.resolved_reference()
    assert reference is not None
    assert (reference.backend, reference.decomposition) == ("timesfm", "vine")
    assert reference.context_length == 730
  s3b = load_study(root / "study_s3b.toml")
  assert s3b.seed_root == s3.seed_root == "s3"
  assert {c.dgp.key for c in s3b.cells()} == {c.dgp.key for c in s3.cells()}
  labels = {c.key.split("__")[-2] for c in s3b.cells()}
  assert labels == {"timestral21", "timesfm9"}


def test_s3_starts_after_the_replicates_that_chose_its_settings() -> None:
  """S3's reps 0-2 chose its feature transform and TS-ICL's augmentation.

  No run, resume or summary of S3 may compute them, while reps 3-12 keep the
  seeds and keys they have in a 13-replicate study, so a cell is the same
  whichever part computes it. The setting the pilot chose must be the one
  every S3 config runs.
  """
  root = _ROOT / "configs"
  for name in ("s3", "s3_d3", "s3b"):
    config = load_study(root / f"study_{name}.toml")
    assert config.feature_transform == "probit"
    assert {c.rep for c in config.cells()} == set(range(3, 13))
    whole = replace(config, first_rep=0)
    assert config.signature(317) == whole.signature(317)
    assert [c.key for c in config.cells()] == [
      c.key for c in whole.cells() if c.rep >= 3
    ]
    with pytest.raises(ValueError, match=r"reps must be in range\(3, 13\)"):
      config.cells([2, 3])


def test_a_first_rep_that_leaves_no_replicate_is_refused(
  register_hermetic_backends: None, tmp_path: Path
) -> None:
  """A study starting at or after its last replicate would run nothing."""
  del register_hermetic_backends
  config = load_study(_write(tmp_path, "first_rep = 1"))
  assert {c.rep for c in config.cells()} == {1}
  with pytest.raises(ValueError, match="first_rep must be below reps=2"):
    load_study(_write(tmp_path, "first_rep = 2"))


def test_s1_d20_rep0_runs_s1s_own_cells() -> None:
  """The d = 20 pilot must compute a cell S1 itself would, and resume into S1.

  It runs on a GPU of its own ahead of S1, into S1's output directory; a
  signature that drifted from S1's would make S1's resume refuse the whole
  directory, and a seed or key that drifted would make S1 recompute the cell
  or pair it with a different truth.
  """
  root = _ROOT / "configs"
  s1 = load_study(root / "study_s1.toml")
  pilot = load_study(root / "study_s1_d20_rep0.toml")
  assert pilot.signature(317) == s1.signature(317)
  assert [(c.dgp.label, c.d, c.n, c.backend, c.rep) for c in pilot.cells()] == [
    ("vine", 20, 1000, "tabpfn-quantiles", 0)
  ]
  by_key = {c.key: c for c in s1.cells()}
  assert {c.key for c in pilot.cells()} <= set(by_key)
  for cell in pilot.cells():
    ours = cell_seeds(cell, pilot, 317)
    assert ours == cell_seeds(by_key[cell.key], s1, 317)


#: S1's signature at base seed 317, as its running jobs wrote it into
#: their output directories' manifests.
_S1_SIGNATURE = (
  "6b130971bc80d91057f25b11ec49deb6e68d5af8e66aad5afc25c52385a8085a"
)


@pytest.mark.parametrize(
  "name", ["s1", "s1_tabicl", "s1_d20", "s1_tabpfn_nori", "s1_d20_rep0"]
)
def test_s1s_signature_is_unchanged_by_new_code(name: str) -> None:
  """S1's configs must keep the signature its running jobs were started under.

  S1 runs for days from a frozen source and is collected with a newer one;
  a code change that moved the signature -- a new default, a new key hashed
  -- would make that collecting resume refuse S1's whole output directory.
  """
  config = load_study(_ROOT / "configs" / f"study_{name}.toml")
  assert config.signature(317) == _S1_SIGNATURE


@pytest.mark.parametrize("name", ["s4_k", "s4_pit", "s4_pit5", "s4_svine"])
def test_the_s4_configs_pair_with_s1s_cells(name: str) -> None:
  """Each S4 cell must face S1's truth, sample, test points and structures.

  S4's differences are paired with S1's stored arms by replicate; a seed,
  key or test design that drifted from S1's would pair each S4 arm with
  another truth or other points, and the paired standard errors would be
  those of unpaired arms.
  """
  root = _ROOT / "configs"
  s1 = load_study(root / "study_s1.toml")
  s4 = load_study(root / f"study_{name}.toml")
  assert s4.seed_root == s1.seed_root
  assert s4.test_sizes() == s1.test_sizes()
  by_key = {c.key: c for c in s1.cells()}
  for cell in s4.cells():
    twin = by_key[replace(cell, pit_folds=5).key]
    assert cell_seeds(cell, s4, 317) | {"torch": 0} == cell_seeds(
      twin, s1, 317
    ) | {"torch": 0}
    for decomposition in s4.decompositions:
      drawn = "vine" if decomposition == "svine" else decomposition
      assert member_seed(cell, s4, 317, decomposition) == member_seed(
        twin, s1, 317, drawn
      )


def test_s4s_five_fold_cells_are_its_in_sample_cells_bar_nori_at_d10() -> None:
  """S4's k = 1 out-of-fold cells must be its in-sample cells at five folds.

  The ablation pairs each in-sample cell with the out-of-fold cell of the
  same truth; a cell the five-fold config lacked, or one it held beyond them,
  would leave an arm unpaired. Its keys are S1's own, so only a signature of
  its own keeps a resume from writing it into S1's output directory; it
  shares S4-pit's, whose keys (pf1) it never meets.
  """
  root = _ROOT / "configs"
  pit = load_study(root / "study_s4_pit.toml")
  pit5 = load_study(root / "study_s4_pit5.toml")
  s1 = load_study(root / "study_s1.toml")
  keys = {c.key for c in pit5.cells()}
  assert keys == {
    replace(c, pit_folds=5).key
    for c in pit.cells()
    if not (c.backend == "nori" and c.d == 10)
  }
  assert len(keys) == 100
  assert keys.isdisjoint(c.key for c in pit.cells())
  assert keys <= {c.key for c in s1.cells()}
  assert pit5.signature(317) != s1.signature(317) == _S1_SIGNATURE


def test_s1_runs_its_decided_grid_replicate_major() -> None:
  """S1's one resumed run must produce exactly the decided grid, by replicate.

  TabICL and Nori are too slow at d = 20, so the grid holds them at d <= 10
  only; and a run cut off before its last replicate must leave a balanced
  design, which it does only if every cell of a replicate runs before any of
  the next.
  """
  s1 = load_study(_ROOT / "configs" / "study_s1.toml")
  cells = s1.cells()
  assert len(cells) == 10 * 3 * 3 * (2 * 3 + 1)
  assert {c.backend for c in cells if c.d == 20} == {"tabpfn-quantiles"}
  assert [c.rep for c in cells] == sorted(c.rep for c in cells)
  per_rep = {r: [c for c in cells if c.rep == r] for r in range(s1.reps)}
  first = [replace(c, rep=0) for c in per_rep[0]]
  assert all([replace(c, rep=0) for c in per_rep[r]] == first for r in per_rep)


#: Each study split into parts by the GPU its cells need.
_PARTS = {
  "s1": ("s1_tabicl", "s1_d20", "s1_tabpfn_nori"),
  "s2": ("s2_tabicl", "s2_tabpfn_nori"),
}


@pytest.mark.parametrize("study", sorted(_PARTS))
def test_a_studys_parts_hold_its_cells_once_under_any_split_by_replicate(
  study: str,
) -> None:
  """A study's parts, split between machines by replicate, must hold it once.

  The machines' output directories do not see each other, so a cell two
  parts held would be computed twice, and one no part held would leave a
  hole. A part whose signature or seeds drifted from the study's would make
  its resume on the merged directory refuse it, or pair a cell with another
  truth. Replicates move between machines as their throughput is measured,
  so this must hold for any assignment, not only the first.
  """
  root = _ROOT / "configs"
  whole = load_study(root / f"study_{study}.toml")
  parts = {
    name: load_study(root / f"study_{name}.toml") for name in _PARTS[study]
  }
  by_key = {c.key: c for c in whole.cells()}
  for part in parts.values():
    assert part.signature(317) == whole.signature(317)
    for cell in part.cells():
      assert cell_seeds(cell, part, 317) == cell_seeds(
        by_key[cell.key], whole, 317
      )

  rng = random.Random(0)
  reps = range(whole.reps)
  assignments = [
    {(name, r): 0 for name in parts for r in reps},
    {
      (name, r): int(name.endswith("_tabpfn_nori") and r >= 5)
      for name in parts
      for r in reps
    },
    *(
      {(name, r): rng.randrange(2) for name in parts for r in reps}
      for _ in range(20)
    ),
  ]
  for assignment in assignments:
    held = [
      cell.key
      for name, part in parts.items()
      for machine in (0, 1)
      for cell in part.cells(
        [r for r in reps if assignment[name, r] == machine]
      )
    ]
    assert len(held) == len(set(held))
    assert set(held) == set(by_key)


def test_the_s1_pilot_is_a_cell_of_one_part() -> None:
  """S1's d = 20 pilot must be a cell of exactly one part, the d = 20 one.

  The pilot runs first and that part's launch leaves its cell out; a pilot
  cell in no part, or in another, would be computed twice or not be S1's.
  """
  root = _ROOT / "configs"
  pilot = {c.key for c in load_study(root / "study_s1_d20_rep0.toml").cells()}
  holders = [
    name
    for name in _PARTS["s1"]
    if pilot <= {c.key for c in load_study(root / f"study_{name}.toml").cells()}
  ]
  assert holders == ["s1_d20"]


def test_a_replicate_outside_the_study_is_refused() -> None:
  """A part launched for a replicate the study lacks must fail at once.

  Kept silently, ``--reps 10`` on a ten-replicate study would compute no
  cell and report success, and the replicate meant would never run.
  """
  s1 = load_study(_ROOT / "configs" / "study_s1.toml")
  assert {c.rep for c in s1.cells([3, 7])} == {3, 7}
  with pytest.raises(ValueError, match=r"reps must be in range\(10\)"):
    s1.cells([9, 10])
