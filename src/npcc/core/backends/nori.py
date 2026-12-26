"""
Synthefy Nori quantile conditional margin.

Nori is an in-context tabular foundation model whose regressor exposes
conditional quantiles directly. It predicts every requested probability level
in a single call.

PDF, CDF, inverse CDF, and grid evaluation are inherited from
:class:`~npcc.core.margin.ConditionalMargin`.

Nori uses a NumPy-facing estimator interface. Input conversion is isolated
inside this adapter, and predictions are immediately converted back to torch
tensors on the input device and with the input dtype.

**One network per checkpoint and device.** A ``NoriRegressor`` builds its
predictor at its first prediction, and the predictor loads ``nori.pt`` into
a fresh module. A margin fits one regressor on the full sample and one per
cross-fitting fold, and a vine fits a margin per variable and per pair, so
every regression paid for a load of the same weights. Each regressor built
here takes instead the network loaded for its checkpoint, device and default
dtype; what differs between fits -- the context rows, the preprocessing
pipelines and their seeds -- stays on the regressor's own predictor. The
network is released once no fitted regressor holds it.

The network is read-only after load: it is loaded in eval mode, and every
pass runs under ``torch.inference_mode``. What a pass does write on it is
per call and the same whoever calls -- each attention layer rebinds views of
its own projection weights -- but a pass also seeds torch's global
generators before it draws the feature positional embeddings, and seeding
and drawing are not one atomic step. Every prediction through a shared
network therefore holds its lock; with one thread the lock is never
contended.

**A pinned checkpoint, read from the cache.** Left to itself, a regressor
asks the Hugging Face Hub for the latest ``nori.pt`` on ``main`` every time
it builds a predictor: three requests per regression, refused under load,
and a model that would change silently with an upload. The checkpoint read
here is the one of :data:`NORI_REVISION`, from the local cache only, and a
missing copy is an error that says how to download that revision; nothing
falls back on another one.

This backend requires the ``synthefy-nori`` optional dependency.
"""

from __future__ import annotations

import copy
import threading
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
import torch
from huggingface_hub import constants as hub_constants
from huggingface_hub import try_to_load_from_cache
from synthefy_nori import NoriRegressor
from synthefy_nori.inference.predictor import NoriPredictor
from synthefy_nori.utils.loading import load_model

from npcc.core._crossfit import PIT_FOLDS
from npcc.core._transform import Transform
from npcc.core.errors import BackendError
from npcc.core.margin import ConditionalMargin, QuantileTableConfig

if TYPE_CHECKING:
  from contextlib import AbstractContextManager

#: The Hugging Face repository the checkpoint is read from.
NORI_REPO = "Synthefy/Nori"

#: The checkpoint file in :data:`NORI_REPO`.
NORI_FILENAME = "nori.pt"

#: The commit of :data:`NORI_REPO` whose checkpoint every fit uses.
NORI_REVISION = "1aca005143362552bb56c62e110ab77767cf4f77"

#: The variant names Nori resolves to :data:`NORI_REPO`.
_PINNED_VARIANTS = frozenset({None, "nori", "nori-6m"})


def pinned_checkpoint(revision: str = NORI_REVISION) -> Path:
  """Return the cached checkpoint of ``revision``, without contacting the hub.

  Parameters
  ----------
  revision : str, default=NORI_REVISION
      The commit of :data:`NORI_REPO` to read.

  Returns
  -------
  pathlib.Path
      The checkpoint file in the local Hugging Face cache.

  Raises
  ------
  BackendError
      If the cache holds no copy of that revision's checkpoint.
  """
  # A cache lookup rather than ``hf_hub_download(local_files_only=True)``:
  # that one builds the hub's request headers all the same, and
  # huggingface_hub 2 asks the hub for its agent registry to build them.
  path = try_to_load_from_cache(NORI_REPO, NORI_FILENAME, revision=revision)
  if not isinstance(path, str):
    raise BackendError(
      f"NoriBackend's checkpoint must be in the Hugging Face cache at "
      f"revision {revision}; got no copy of {NORI_REPO}/{NORI_FILENAME} "
      f"under {hub_constants.HF_HUB_CACHE}. Download that revision once, on "
      f"a machine with network access and the same cache: hf download "
      f"{NORI_REPO} {NORI_FILENAME} --revision {revision}"
    )
  return Path(path)


def _device(regressor: NoriRegressor) -> torch.device:
  """The device ``regressor``'s predictor runs on, as Nori resolves it."""
  if regressor.device is None:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  return torch.device(regressor.device)


class _SharedNetwork:
  """A loaded network, the file it came from, and the lock passes hold.

  A lock cannot be copied or pickled, so a pickle carries the network alone
  and gets a lock of its own. A deep copy is the same object: the network is
  read-only, and copying it is what this module exists to avoid.
  """

  path: Path
  module: torch.nn.Module
  lock: threading.Lock

  def __init__(self, path: Path, module: torch.nn.Module) -> None:
    self.path = path
    self.module = module
    self.lock = threading.Lock()

  def __deepcopy__(self, memo: dict[int, object]) -> Self:
    return self

  def __getstate__(self) -> tuple[Path, torch.nn.Module]:
    return self.path, self.module

  def __setstate__(self, state: tuple[Path, torch.nn.Module]) -> None:
    self.path, self.module = state
    self.lock = threading.Lock()


_networks: weakref.WeakValueDictionary[
  tuple[str, str, torch.dtype], _SharedNetwork
] = weakref.WeakValueDictionary()
_networks_lock = threading.Lock()


def _checkpoint(regressor: NoriRegressor) -> str:
  """What tells ``regressor``'s checkpoint apart from any other.

  A local ``model_path`` is its own checkpoint; otherwise it is the pinned
  revision of :data:`NORI_REPO`, and a variant from another repository is
  refused, since that revision does not name a commit of it.
  """
  if regressor.model_path is not None:
    return str(Path(regressor.model_path).resolve())
  if regressor.model not in _PINNED_VARIANTS:
    raise BackendError(
      f"NoriBackend's model must be one of 'nori' or 'nori-6m', the "
      f"variants of {NORI_REPO} pinned at revision {NORI_REVISION}; got "
      f"{regressor.model!r}. Pass model_path= with a local checkpoint to "
      "use another variant."
    )
  return f"hub:{NORI_REPO}@{NORI_REVISION}"


def _shared_network(regressor: NoriRegressor) -> _SharedNetwork:
  """Return the network for ``regressor``'s settings, loading it on first use.

  It is loaded by Nori's own loader, so its weights are the ones the
  regressor's predictor would load for itself, and moved to the regressor's
  device before any regressor is handed it, so one predicting on another
  thread never meets it half moved. Its key is what tells two networks
  apart: the checkpoint, the device, and the default dtype the module is
  built in.
  """
  checkpoint = _checkpoint(regressor)
  device = _device(regressor)
  if device.type == "cuda" and device.index is None:
    device = torch.device("cuda", torch.cuda.current_device())
  key = (checkpoint, str(device), torch.get_default_dtype())
  with _networks_lock:
    network = _networks.get(key)
    if network is None:
      if regressor.model_path is None:
        path = pinned_checkpoint()
      else:
        path = Path(regressor.model_path)
      module = load_model(model_path=str(path))
      module.to(device)
      network = _SharedNetwork(path, module)
      _networks[key] = network
  return network


class SharedNoriRegressor(NoriRegressor):
  """A ``NoriRegressor`` that shares its network with every other one.

  It takes ``NoriRegressor``'s parameters unchanged, so its ``get_params``
  and everything keyed by them are those of the class it extends. Where Nori
  would load a checkpoint, its predictor takes the network loaded for its
  checkpoint, device and default dtype; every prediction holds that
  network's lock.
  """

  network_: _SharedNetwork

  def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
    """Fit the regressor and take the network its settings share.

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Training features.
    y : numpy.ndarray of shape (n_samples,)
        Training targets.

    Returns
    -------
    SharedNoriRegressor
        This regressor, fitted.
    """
    # Held from the fit on, so a margin's full-sample regressor keeps the
    # network alive while its fold regressors are fitted and dropped.
    self.network_ = _shared_network(self)
    super().fit(X, y)
    return self

  def predict(
    self,
    X: np.ndarray,
    *,
    output_type: str = "mean",
    quantiles: list[float] | None = None,
    discretize: str | None = None,
    categorical_levels: list[float] | None = None,
  ) -> np.ndarray | dict[str, np.ndarray]:
    """Predict while holding the shared network's lock.

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Test features.
    output_type : str, default="mean"
        Forwarded to ``NoriRegressor.predict``.
    quantiles : list of float, optional
        Forwarded to ``NoriRegressor.predict``.
    discretize : str, optional
        Forwarded to ``NoriRegressor.predict``.
    categorical_levels : list of float, optional
        Forwarded to ``NoriRegressor.predict``.

    Returns
    -------
    numpy.ndarray or dict of str to numpy.ndarray
        What ``NoriRegressor.predict`` returns.
    """
    with self._passes():
      return super().predict(
        X,
        output_type=output_type,
        quantiles=quantiles,
        discretize=discretize,
        categorical_levels=categorical_levels,
      )

  def _get_predictor(self) -> NoriPredictor:
    """Build Nori's predictor on the shared network, as Nori builds its own.

    The arguments are those ``NoriRegressor._get_predictor`` passes, with
    the shared module in place of the checkpoint it would load.
    """
    if self._predictor is None:
      network = self.__dict__.get("network_")
      if network is None:
        network = self.network_ = _shared_network(self)
      self._predictor = NoriPredictor(
        device=_device(self),
        model_path=str(network.path),
        model=network.module,
        inference_config=self.inference_config,
        augmentations=self.augmentations,
        yj_skew_threshold=self.yj_skew_threshold,
        quantile_collapse=self.quantile_collapse,
        bar_temperature=self.bar_temperature,
        bar_point_estimator=self.bar_point_estimator,
        discrete_y_snap_max_unique=self.discrete_y_snap_max_unique,
      )
    return cast("NoriPredictor", self._predictor)

  def _passes(self) -> AbstractContextManager[object]:
    """The lock of the shared network, or none for weights of its own."""
    network: _SharedNetwork | None = self.__dict__.get("network_")
    if network is None and self._predictor is None:
      network = self.network_ = _shared_network(self)
    return nullcontext() if network is None else network.lock

  def __deepcopy__(self, memo: dict[int, object]) -> Self:
    """A copy whose predictor runs on the network this one shares.

    pyvinecopulib deep-copies a margin that stands at several positions of a
    vine; copied the ordinary way, the predictor would take a copy of the
    module along with its own state.
    """
    network: _SharedNetwork | None = self.__dict__.get("network_")
    if network is not None:
      memo[id(network.module)] = network.module
    duplicate = type(self).__new__(type(self))
    memo[id(self)] = duplicate
    for name, value in self.__dict__.items():
      duplicate.__dict__[name] = copy.deepcopy(value, memo)
    return duplicate

  def __getstate__(self) -> dict[str, object]:
    """Nori's own state, without the table entry it is reached through."""
    state: dict[str, object] = super().__getstate__()
    state.pop("network_", None)
    return state


class NoriBackend(ConditionalMargin):
  """Conditional margin using Synthefy Nori's quantile output.

  Parameters
  ----------
  transform
    Response transformation inherited from
    :class:`~npcc.core.margin.ConditionalMargin`.
  quantile_table_config
    Quantile-table reconstruction configuration.
  eps
    Distance used when clipping values away from the boundaries of
    ``(0, 1)`` before the logit or probit transform.
  device
    Device used by Nori and returned tensors.
  batch_size
    Maximum number of conditioning rows evaluated in one prediction call.
  pit_folds
    Number of folds the fitted rows' probability integral transforms are
    cross-fitted over.
  noise_feature_seed
    Seed of the auxiliary feature an unconditional fit conditions on; see
    :class:`~npcc.core.margin.ConditionalMargin`.
  **nori_kwargs
    Additional arguments passed to ``NoriRegressor``.
  """

  #: Nori drops a constant feature and cannot be fitted on none.
  requires_features = True

  model_: SharedNoriRegressor | None

  def __init__(
    self,
    *,
    transform: Transform = "logit",
    quantile_table_config: QuantileTableConfig | None = None,
    eps: float = 1e-6,
    device: str | torch.device | None = None,
    batch_size: int | None = None,
    pit_folds: int = PIT_FOLDS,
    noise_feature_seed: int | None = None,
    **nori_kwargs: Any,  # noqa: ANN401 - forwarded to NoriRegressor
  ) -> None:
    super().__init__(
      transform=transform,
      quantile_table_config=quantile_table_config,
      eps=eps,
      device=device,
      batch_size=batch_size,
      pit_folds=pit_folds,
      noise_feature_seed=noise_feature_seed,
    )
    self.nori_kwargs = dict(nori_kwargs)
    self.nori_kwargs.setdefault("device", str(self._device))
    self.model_ = None

  def _fit_model(
    self,
    x: torch.Tensor,
    z: torch.Tensor,
  ) -> None:
    """Prepare Nori for conditional prediction."""
    model = SharedNoriRegressor(**self.nori_kwargs)

    x_host = (
      x.detach()
      .to(
        device="cpu",
        dtype=torch.float32,
      )
      .numpy()
    )
    z_host = (
      z.detach()
      .to(
        device="cpu",
        dtype=torch.float64,
      )
      .numpy()
    )

    model.fit(x_host, z_host)

    self.model_ = model

  def _predict_quantiles(
    self,
    x: torch.Tensor,
    alphas: torch.Tensor,
  ) -> torch.Tensor:
    """Predict one quantile table for a chunk of conditioning rows.

    Nori documents ``(len(quantiles), n_samples)``, so the levels lead.
    """
    assert self.model_ is not None

    x_host = (
      x.detach()
      .to(
        device="cpu",
        dtype=torch.float64,
      )
      .numpy()
    )

    predicted = self.model_.predict(
      x_host,
      output_type="quantiles",
      quantiles=alphas.tolist(),
    )

    return self._quantile_rows(predicted, x, levels_first=True)
