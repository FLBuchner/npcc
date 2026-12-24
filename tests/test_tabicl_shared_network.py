"""TabICL's fitted regressors share one network per checkpoint and device.

The hermetic tests replace TabICL's checkpoint loader with a small module and
count what it builds. The tests that compare predictions need the real
weights, and skip where they cannot be loaded.
"""

from __future__ import annotations

import copy
import gc
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("tabicl")

from tabicl import TabICLRegressor

from npcc.core.backends import tabicl as adapter
from npcc.core.backends.tabicl import SharedTabICLRegressor, TabICLBackend
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import ArmSpec

_ROOT = Path(__file__).resolve().parents[1]

#: The checkpoint a regressor loads when it names none.
_CHECKPOINT = TabICLRegressor().checkpoint_version


def _cuda_available() -> bool:
  return torch.cuda.is_available()


# The marks go on the param: `-m "not cuda"` deselects the GPU half, and
# `skipif` keeps an explicit `-m cuda` safe on a machine without one.
_DEVICES = [
  "cpu",
  pytest.param(
    "cuda",
    marks=[
      pytest.mark.cuda,
      pytest.mark.skipif(not _cuda_available(), reason="needs a CUDA device"),
    ],
  ),
]


@pytest.fixture
def empty_table(monkeypatch: pytest.MonkeyPatch) -> None:
  """Start the table of loaded networks empty, so no test sees another's."""
  monkeypatch.setattr(adapter, "_networks", weakref.WeakValueDictionary())


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch, empty_table: None) -> list[str]:
  """Replace TabICL's checkpoint loader; return each checkpoint it loads."""
  loaded: list[str] = []

  def load(self: TabICLRegressor) -> None:
    self.model_ = torch.nn.Linear(1, 1)
    self.model_path_ = Path(self.checkpoint_version)
    loaded.append(self.checkpoint_version)

  monkeypatch.setattr(TabICLRegressor, "_load_model", load)
  return loaded


def _data(seed: int, n: int = 96) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  x = rng.normal(size=(n, 3))
  y = x @ np.array([1.0, -0.5, 0.25]) + rng.normal(scale=0.5, size=n)
  return x, y


def _fitted(
  device: str = "cpu", checkpoint: str = _CHECKPOINT
) -> SharedTabICLRegressor:
  x, y = _data(0)
  regressor = SharedTabICLRegressor(
    n_estimators=1, device=device, checkpoint_version=checkpoint
  )
  return regressor.fit(x, y)


def test_fits_with_the_same_settings_load_one_network(
  loads: list[str],
) -> None:
  """Two fits with the same settings must hold one network between them.

  ``TabICLRegressor.fit`` loads a fresh copy of the weights, about 113 MB,
  and a d = 10 vine fits some 450 regressors; a table that missed would let
  every one keep its own copy again, which is what made such a vine need an
  80 GB card.
  """
  first, second = _fitted(), _fitted()
  assert first.model_ is second.model_
  assert loads == [_CHECKPOINT]


@pytest.mark.parametrize(
  ("device", "checkpoint"),
  [("meta", _CHECKPOINT), ("cpu", "another.ckpt")],
  ids=["device", "checkpoint"],
)
def test_another_device_or_checkpoint_loads_its_own_network(
  loads: list[str], device: str, checkpoint: str
) -> None:
  """A fit on another device or checkpoint must not reuse a network.

  A table keyed too coarsely would hand a regressor weights on the wrong
  device, which fails, or another checkpoint's weights, which does not: it
  predicts quietly from a different model.
  """
  first, second = _fitted(), _fitted(device, checkpoint)
  assert len({id(first.model_), id(second.model_)}) == 2
  assert loads == [_CHECKPOINT, checkpoint]


def test_a_network_no_regressor_holds_is_released(loads: list[str]) -> None:
  """Once the last regressor holding a network is gone, the network goes too.

  A study drops each fitted model and empties the CUDA cache before the next
  one; a table that kept every network it loaded would hold each checkpoint's
  weights on the device for the rest of the process.
  """
  regressor = _fitted()
  del regressor
  gc.collect()
  _fitted()
  assert loads == [_CHECKPOINT, _CHECKPOINT]


def test_a_deep_copy_shares_the_network(loads: list[str]) -> None:
  """A deep copy of a fitted regressor reuses the network, lock and all.

  pyvinecopulib deep-copies a margin that stands at several positions of a
  vine. Copied the ordinary way, the network's lock raises, and the module
  would be duplicated, which is the copy this adapter exists to avoid.
  """
  original = _fitted()
  duplicate = copy.deepcopy(original)
  assert duplicate.model_ is original.model_
  assert loads == [_CHECKPOINT]


def test_passes_through_a_shared_network_take_turns(
  loads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
  """Regressors on two threads never run TabICL through one network at once.

  Every pass reconfigures the network's inference managers from its own
  regressor's settings and then runs; two threads interleaving those steps
  would run one regressor under the other's settings. A study runs cells on
  threads when given ``--workers``.
  """
  del loads
  running, most = [0], [0]
  guard = threading.Lock()
  fit = TabICLRegressor.fit

  def overlapping(
    self: TabICLRegressor, X: np.ndarray, y: np.ndarray
  ) -> TabICLRegressor:
    with guard:
      running[0] += 1
      most[0] = max(most[0], running[0])
    time.sleep(0.005)
    with guard:
      running[0] -= 1
    return fit(self, X, y)

  monkeypatch.setattr(TabICLRegressor, "fit", overlapping)
  fitted: list[SharedTabICLRegressor] = []

  def work() -> None:
    for _ in range(3):
      fitted.append(_fitted())

  threads = [threading.Thread(target=work) for _ in range(4)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert len(fitted) == 12
  assert most[0] == 1


def test_the_backend_fits_a_sharing_regressor(loads: list[str]) -> None:
  """The backend must build the sharing regressor, not TabICL's own.

  The table does nothing unless ``TabICLBackend`` constructs the subclass,
  and a revert of that one line would leave every other test here passing.
  """
  x, y = _data(0)
  margins = [TabICLBackend(model_kwargs={"n_estimators": 1}) for _ in range(2)]
  for margin in margins:
    margin._fit_model(torch.as_tensor(x), torch.as_tensor(y))
  models = [margin.model_ for margin in margins]
  assert all(isinstance(m, SharedTabICLRegressor) for m in models)
  assert len({id(m.model_) for m in models if m is not None}) == 1
  assert loads == [_CHECKPOINT]


def test_sharing_keeps_the_regressor_parameters() -> None:
  """The subclass must take exactly TabICL's parameters.

  ``get_params`` is what scikit-learn clones and prints a regressor from; a
  subclass that added or renamed one would change both.
  """
  assert SharedTabICLRegressor().get_params() == TabICLRegressor().get_params()


def _make(
  cls: type[TabICLRegressor], device: str, *, use_amp: bool | str = "auto"
) -> TabICLRegressor:
  """A small regressor of class ``cls``, seeded so two fits agree."""
  return cls(n_estimators=2, device=device, random_state=0, use_amp=use_amp)


def _quantiles(
  regressors: list[TabICLRegressor],
  data: list[tuple[np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
  """Fit every regressor, then predict with each, interleaved as a vine is."""
  alphas = [0.05, 0.25, 0.5, 0.75, 0.95]
  try:
    for regressor, (x, y) in zip(regressors, data, strict=True):
      regressor.fit(x, y)
  except Exception as exc:  # noqa: BLE001 - weight download / runtime issues
    pytest.skip(f"TabICL unavailable at runtime: {exc}")
  test = _data(99, n=40)[0]

  def predict() -> list[np.ndarray]:
    return [
      np.asarray(r.predict(test, output_type="quantiles", alphas=alphas))
      for r in regressors
    ]

  out = predict()
  # A second round, after every other regressor has run on the network.
  for first, second in zip(out, predict(), strict=True):
    np.testing.assert_array_equal(first, second)
  return out


@pytest.mark.parametrize("device", _DEVICES)
def test_shared_quantiles_are_bit_identical(
  empty_table: None, device: str
) -> None:
  """Quantiles from a shared network must equal those from a private one.

  The module would be unsafe to share if a fit or a prediction left anything
  on it that a later call reads; this is where that would show, and to the
  last bit, since a study compares arms fitted under both.
  """
  data = [_data(1), _data(2)]
  shared = _quantiles(
    [_make(SharedTabICLRegressor, device) for _ in data], data
  )
  private = _quantiles([_make(TabICLRegressor, device) for _ in data], data)
  for got, want in zip(shared, private, strict=True):
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("device", _DEVICES)
def test_inference_settings_do_not_carry_over(
  empty_table: None, device: str
) -> None:
  """A regressor's inference settings must not leak to the next one.

  Each of the network's inference managers is reconfigured before every
  pass, from the calling regressor's settings. If one were configured once
  and kept, a regressor with mixed precision off would run under the
  previous caller's, and on a GPU its quantiles would move.
  """
  data = [_data(1), _data(2)]
  amp = [True, False]
  shared = _quantiles(
    [_make(SharedTabICLRegressor, device, use_amp=a) for a in amp], data
  )
  private = _quantiles(
    [_make(TabICLRegressor, device, use_amp=a) for a in amp], data
  )
  for got, want in zip(shared, private, strict=True):
    np.testing.assert_array_equal(got, want)


def test_the_arm_key_and_study_signature_are_unchanged() -> None:
  """Sharing the network must not move a cell's keys.

  S1's TabICL cells are resumed by the study signature and its arms recorded
  by their key; a change to either would orphan every cell already run. The
  values are the ones the parent commit, ced0c03, computes, and the ones the
  S1 run records.
  """
  assert ArmSpec("vine").key == "0058c9a35922b553"
  config = load_study(_ROOT / "configs" / "study_s1_tabicl.toml")
  assert config.signature(317) == (
    "6b130971bc80d91057f25b11ec49deb6e68d5af8e66aad5afc25c52385a8085a"
  )
