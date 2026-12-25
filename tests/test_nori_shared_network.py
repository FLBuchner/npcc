"""Nori's regressors share one network, read offline at a pinned revision.

The hermetic tests build a Hugging Face cache of their own, block every
socket, and replace Nori's checkpoint loader and predictor with small fakes
that count what they are given. The test that compares predictions needs the
real weights, and skips where the pinned revision is not cached.
"""

from __future__ import annotations

import copy
import gc
import importlib
import socket
import threading
import time
import weakref
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from pyvinecopulib import RVineStructure

pytest.importorskip("synthefy_nori")

import synthefy_nori.inference.predictor as nori_predictor
from huggingface_hub import constants as hub_constants
from synthefy_nori import NoriRegressor

from npcc.core import (
  BackendError,
  FitControlsRosenblattVinecop,
  QuantileTableConfig,
  RosenblattVinecop,
)
from npcc.core.backends import nori as adapter
from npcc.core.backends.nori import (
  NORI_REVISION,
  NoriBackend,
  SharedNoriRegressor,
)

#: The revision every Nori log and cache of the study names.
_STUDY_REVISION = "1aca005143362552bb56c62e110ab77767cf4f77"


class _FakePredictor:
  """Stands in for ``NoriPredictor``: a Normal(0, 1) quantile bank.

  It keeps the module and settings it was built with, so a test can see
  which network a regressor's predictor runs on.
  """

  regression_head = "pinball"

  def __init__(
    self, *, device: torch.device, model: torch.nn.Module, **settings: object
  ) -> None:
    self.device = device
    self.model = model
    self.settings = settings

  def predict(
    self,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    return_distribution: bool = False,
  ) -> torch.Tensor:
    del x_train, y_train, return_distribution
    taus = (torch.arange(99, dtype=torch.float64) + 1.0) / 100.0
    bank = cast("torch.Tensor", torch.special.ndtri(taus))
    return bank.expand(x_test.shape[0], -1)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
  """Fail every attempt to open a connection; return what was attempted."""
  attempts: list[str] = []

  def refuse(*args: object, **kwargs: object) -> None:
    attempts.append(repr(args[:2]))
    raise OSError("the network is closed to this test")

  monkeypatch.setattr(socket, "getaddrinfo", refuse)
  monkeypatch.setattr(socket, "create_connection", refuse)
  monkeypatch.setattr(socket.socket, "connect", refuse)
  monkeypatch.setattr(socket.socket, "connect_ex", refuse)
  return attempts


def _cache_with(root: Path, revision: str) -> Path:
  """A Hugging Face cache holding ``revision``'s checkpoint; return its file."""
  snapshot = root / "models--Synthefy--Nori" / "snapshots" / revision
  snapshot.mkdir(parents=True)
  checkpoint = snapshot / "nori.pt"
  checkpoint.write_bytes(b"weights")
  return checkpoint


@pytest.fixture
def hub_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
  """Point the Hugging Face cache at an empty directory of this test's.

  The client is left online, and with nothing it remembers from earlier
  tests: huggingface_hub 2 fetches its agent registry from the hub the
  first time a process builds request headers, unless a copy of the last
  day sits in ``HF_HOME``. Reset here, any header built during a test asks
  the hub, whatever ran before it in the same worker. Version 1 reads its
  agent from the environment alone, and has no registry to reset.
  """
  monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path))
  monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
  agent = importlib.import_module("huggingface_hub.utils._detect_agent")
  if hasattr(agent, "_registry"):
    monkeypatch.setattr(agent, "_registry", None)
    monkeypatch.setattr(
      hub_constants, "AGENT_HARNESSES_PATH", str(tmp_path / "agents.json")
    )
  return tmp_path


@pytest.fixture
def downloads(
  monkeypatch: pytest.MonkeyPatch, hub_cache: Path, no_network: list[str]
) -> list[dict[str, object]]:
  """Record every checkpoint lookup, made by the real hub client, offline."""
  _cache_with(hub_cache, NORI_REVISION)
  calls: list[dict[str, object]] = []
  lookup = adapter.try_to_load_from_cache

  def recorded(repo_id: str, filename: str, *, revision: str) -> object:
    calls.append(
      {"repo_id": repo_id, "filename": filename, "revision": revision}
    )
    return lookup(repo_id, filename, revision=revision)

  monkeypatch.setattr(adapter, "try_to_load_from_cache", recorded)
  return calls


@pytest.fixture
def loads(
  monkeypatch: pytest.MonkeyPatch, downloads: list[dict[str, object]]
) -> list[str]:
  """Fake Nori's loader and predictor; return each checkpoint loaded."""
  del downloads
  monkeypatch.setattr(adapter, "_networks", weakref.WeakValueDictionary())
  loaded: list[str] = []

  def load(model_path: str) -> torch.nn.Module:
    loaded.append(model_path)
    return torch.nn.Linear(1, 1)

  monkeypatch.setattr(adapter, "load_model", load)
  monkeypatch.setattr(adapter, "NoriPredictor", _FakePredictor)
  return loaded


def _data(seed: int, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  x = rng.normal(size=(n, 3))
  y = x @ np.array([1.0, -0.5, 0.25]) + rng.normal(scale=0.5, size=n)
  return x, y


def _predicted(**settings: object) -> SharedNoriRegressor:
  """A regressor fitted and asked for quantiles, so its predictor exists."""
  x, y = _data(0)
  regressor = SharedNoriRegressor(device="cpu", **settings).fit(x, y)
  regressor.predict(x[:4], output_type="quantiles", quantiles=[0.25, 0.75])
  return regressor


def _module(regressor: SharedNoriRegressor) -> torch.nn.Module:
  model = regressor._get_predictor().model
  assert model is not None
  return model


def test_the_revision_is_the_one_the_study_names() -> None:
  """The pinned revision must be the commit the study's logs record.

  Every cache and log of the study names this commit of Synthefy/Nori; a
  constant edited by mistake would fit a different model under the same
  arm keys.
  """
  assert NORI_REVISION == _STUDY_REVISION


def test_a_vine_fit_loads_the_network_once(
  loads: list[str],
  downloads: list[dict[str, object]],
  no_network: list[str],
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A vine fit loads the checkpoint once, offline, at the pinned revision.

  A margin fits a regressor on the full sample and one per fold, and each of
  Nori's own regressors loaded ``nori.pt`` and asked the hub for the latest
  commit on ``main``: some 0.5 s and three requests per regression, refused
  under load, and a model that an upload would change. Here every
  regression of the vine must take the one network, which must come from
  the cache, at the pinned commit, with no connection attempted.
  """
  fitted: list[SharedNoriRegressor] = []
  fit = SharedNoriRegressor.fit

  def counted(
    self: SharedNoriRegressor, X: np.ndarray, y: np.ndarray
  ) -> SharedNoriRegressor:
    fitted.append(self)
    return fit(self, X, y)

  monkeypatch.setattr(SharedNoriRegressor, "fit", counted)
  u = torch.rand(
    (60, 3), generator=torch.Generator().manual_seed(0), dtype=torch.float64
  )
  controls = FitControlsRosenblattVinecop(
    backend="nori",
    device="cpu",
    quantile_table_config=QuantileTableConfig(n_quantiles=41),
  )
  structure = RVineStructure.from_order([1, 2, 3])
  vine = RosenblattVinecop(None, structure, device="cpu").fit(u, controls)
  assert torch.isfinite(vine.pdf(u[:5])).all()

  # Six margins, each fitted on its full sample, and fold refits besides.
  assert len(fitted) > 6
  assert len({id(_module(r)) for r in fitted}) == 1
  cached = Path(hub_constants.HF_HUB_CACHE).joinpath(
    "models--Synthefy--Nori", "snapshots", _STUDY_REVISION, "nori.pt"
  )
  assert loads == [str(cached)]
  assert downloads == [
    {
      "repo_id": "Synthefy/Nori",
      "filename": "nori.pt",
      "revision": _STUDY_REVISION,
    }
  ]
  assert no_network == []


def test_a_missing_checkpoint_says_how_to_download_it(
  hub_cache: Path, no_network: list[str]
) -> None:
  """An uncached revision is an error naming the command that fetches it.

  A download in its place would go to the hub, and Nori's own loader would
  fall back on ``main``; either way a job would run on whatever the hub
  serves, or hang on it, rather than stop.
  """
  _cache_with(hub_cache, "0" * 40)
  with pytest.raises(BackendError) as raised:
    SharedNoriRegressor(device="cpu").fit(*_data(0))
  message = str(raised.value)
  assert "NoriBackend's checkpoint must be in the Hugging Face cache" in message
  assert str(hub_cache) in message
  assert (
    f"hf download Synthefy/Nori nori.pt --revision {_STUDY_REVISION}" in message
  )
  assert no_network == []


def test_another_variant_is_refused(loads: list[str]) -> None:
  """A variant from another repository must not run on the pinned commit.

  ``model="nori-30m"`` names a different repository, which the pinned
  revision is not a commit of; reading it would need a revision of its own.
  """
  with pytest.raises(BackendError, match="nori-30m"):
    SharedNoriRegressor(device="cpu", model="nori-30m").fit(*_data(0))
  assert loads == []


def test_a_local_checkpoint_skips_the_hub(
  loads: list[str], downloads: list[dict[str, object]], tmp_path: Path
) -> None:
  """A ``model_path`` given is loaded as it is, with no lookup at all."""
  path = tmp_path / "own.pt"
  path.write_bytes(b"weights")
  _predicted(model_path=str(path))
  assert loads == [str(path)]
  assert downloads == []


def test_another_device_loads_its_own_network(loads: list[str]) -> None:
  """A regressor on another device must not reuse a network.

  A table keyed too coarsely would hand a regressor weights on the wrong
  device, and its first pass would fail there.
  """
  first = _predicted()
  second = SharedNoriRegressor(device="meta").fit(*_data(0))
  assert second.network_.module is not _module(first)
  assert len(loads) == 2


def test_a_network_no_regressor_holds_is_released(loads: list[str]) -> None:
  """Once the last regressor holding a network is gone, the network goes too.

  A study drops each fitted model and empties the CUDA cache before the next
  one; a table that kept every network it loaded would hold it for the rest
  of the process.
  """
  regressor = _predicted()
  del regressor
  gc.collect()
  _predicted()
  assert len(loads) == 2


def test_a_deep_copy_shares_the_network(loads: list[str]) -> None:
  """A deep copy of a fitted regressor runs on the same network.

  pyvinecopulib deep-copies a margin that stands at several positions of a
  vine. Copied the ordinary way, the lock raises, and the predictor would
  take a copy of the module, the copy this adapter exists to avoid.
  """
  original = _predicted()
  duplicate = copy.deepcopy(original)
  assert _module(duplicate) is _module(original)
  assert duplicate._get_predictor() is not original._get_predictor()
  assert duplicate.network_ is original.network_
  assert len(loads) == 1


def test_predictions_through_a_shared_network_take_turns(
  loads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
  """Regressors on two threads never run Nori through one network at once.

  A pass seeds torch's global generators and then draws the feature
  positional embeddings; two threads interleaving those steps would each
  draw from the other's state. A study runs cells on threads when given
  ``--workers``.
  """
  del loads
  running, most = [0], [0]
  guard = threading.Lock()
  predict = _FakePredictor.predict

  def overlapping(
    self: _FakePredictor,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    return_distribution: bool = False,
  ) -> torch.Tensor:
    with guard:
      running[0] += 1
      most[0] = max(most[0], running[0])
    time.sleep(0.005)
    with guard:
      running[0] -= 1
    return predict(
      self, x_train, y_train, x_test, return_distribution=return_distribution
    )

  monkeypatch.setattr(_FakePredictor, "predict", overlapping)
  done: list[SharedNoriRegressor] = []

  def work() -> None:
    for _ in range(3):
      done.append(_predicted())

  threads = [threading.Thread(target=work) for _ in range(4)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert len(done) == 12
  assert most[0] == 1


def test_the_backend_fits_a_sharing_regressor(loads: list[str]) -> None:
  """The backend must build the sharing regressor, not Nori's own.

  The table does nothing unless ``NoriBackend`` constructs the subclass, and
  a revert of that one line would leave every other test here passing.
  """
  x, y = _data(0)
  margins = [NoriBackend(device="cpu") for _ in range(2)]
  for margin in margins:
    margin._fit_model(torch.as_tensor(x), torch.as_tensor(y))
  models = [margin.model_ for margin in margins]
  assert all(isinstance(m, SharedNoriRegressor) for m in models)
  assert len({id(m.network_) for m in models if m is not None}) == 1
  assert len(loads) == 1


def test_the_predictor_is_built_as_nori_builds_it(
  loads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
  """The shared predictor must take every setting Nori's own would.

  ``SharedNoriRegressor`` builds the predictor itself, to hand it the shared
  module; a setting Nori starts passing in a later release, and this
  adapter does not, would change predictions with no error.
  """
  del loads
  modules: list[torch.nn.Module] = []

  def load(model_path: str, mask_prediction: bool = False) -> torch.nn.Module:
    del model_path, mask_prediction
    modules.append(torch.nn.Linear(1, 1))
    return modules[-1]

  monkeypatch.setattr(nori_predictor, "load_model", load)
  monkeypatch.setattr(adapter, "NoriPredictor", nori_predictor.NoriPredictor)
  settings = {"quantile_collapse": "median", "yj_skew_threshold": 3.0}
  path = adapter.pinned_checkpoint()
  ours = SharedNoriRegressor(device="cpu", **settings)._get_predictor()
  theirs = NoriRegressor(
    model_path=str(path), device="cpu", **settings
  )._get_predictor()

  def state(predictor: object) -> dict[str, object]:
    built = vars(predictor)
    # The pipelines' steps print with their addresses; they are built from
    # the inference config and the seeds, which are compared, so their
    # classes are what is left to compare.
    steps = [
      [type(s).__name__ for s in p] for p in built["preprocess_pipelines"]
    ]
    skip = {"model", "preprocess_pipelines"}
    return {"steps": steps} | {k: v for k, v in built.items() if k not in skip}

  assert ours.model is not theirs.model
  assert repr(state(ours)) == repr(state(theirs))


def test_sharing_keeps_the_regressor_parameters() -> None:
  """The subclass must take exactly Nori's parameters.

  ``get_params`` is what scikit-learn clones and prints a regressor from; a
  subclass that added or renamed one would change both.
  """
  assert SharedNoriRegressor().get_params() == NoriRegressor().get_params()


# On a CPU, one prediction of the real model takes about a minute; the mark
# goes on the param, so `-m "not cuda"` deselects it and `skipif` keeps an
# explicit `-m cuda` safe on a machine without a device.
@pytest.mark.parametrize(
  "device",
  [
    pytest.param(
      "cuda",
      marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(
          not torch.cuda.is_available(), reason="needs a CUDA device"
        ),
      ],
    )
  ],
)
def test_shared_quantiles_are_bit_identical(
  monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
  """Quantiles from a shared network must equal those from a private one.

  The module would be unsafe to share if a prediction left anything on it
  that a later one reads; this is where that would show, and to the last
  bit, since the study's Nori cells were fitted with a network per
  regressor.
  """
  monkeypatch.setattr(adapter, "_networks", weakref.WeakValueDictionary())
  try:
    path = adapter.pinned_checkpoint()
  except BackendError as exc:
    pytest.skip(f"the pinned Nori checkpoint is not cached: {exc}")
  data = [_data(1), _data(2)]
  test = _data(99, n=40)[0]
  levels = [0.05, 0.25, 0.5, 0.75, 0.95]

  def quantiles(
    make: type[NoriRegressor], **kwargs: object
  ) -> list[np.ndarray]:
    regressors = [make(device=device, **kwargs).fit(x, y) for x, y in data]

    def predict() -> list[np.ndarray]:
      return [
        np.asarray(r.predict(test, output_type="quantiles", quantiles=levels))
        for r in regressors
      ]

    first = predict()
    # A second round, after every other regressor has run on the network.
    for once, again in zip(first, predict(), strict=True):
      np.testing.assert_array_equal(once, again)
    return first

  shared = quantiles(SharedNoriRegressor)
  private = quantiles(NoriRegressor, model_path=str(path))
  for got, want in zip(shared, private, strict=True):
    np.testing.assert_array_equal(got, want)
