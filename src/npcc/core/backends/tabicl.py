"""
TabICL quantile conditional margin.

TabICL is an in-context tabular foundation model whose regressor exposes
conditional quantiles directly. It predicts every requested probability level
in a single call.

PDF, CDF, inverse CDF, and grid evaluation are inherited from
:class:`~npcc.core.margin.ConditionalMargin`.

TabICL uses a NumPy-facing estimator interface. Input conversion is isolated
inside this adapter, and predictions are immediately converted back to torch
tensors on the input device and with the input dtype.

**One network per checkpoint.** ``TabICLRegressor.fit`` loads its checkpoint
into a fresh module, about 113 MB, and keeps it on its device for as long as
the regressor lives. A vine fits a margin per variable and two per pair, all
from one checkpoint, so a d = 10 vine of five members held some 450 copies of
the same weights. Each regressor built here takes instead the network loaded
for its checkpoint, device and default dtype, and fit never loads another
copy. The network is released once no fitted regressor holds it.

The network is read-only after load. TabICL is never fine-tuned and runs
every pass in eval mode under ``torch.no_grad``; what differs between fits
(context rows, preprocessing, ensemble members, inference settings) stays on
the regressor. What a pass does write on the module is per call: each of its
inference managers is reconfigured from the calling regressor's own settings
before every pass, and its rotary-embedding cache holds position-by-frequency
products, one row per feature position up to the widest table seen, that are
the same whoever computed them. Reconfiguring and running are not one atomic
step, so every fit and prediction through a shared network holds its lock;
with one thread the lock is never contended.

This backend requires the ``tabicl`` optional dependency.
"""

from __future__ import annotations

import threading
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, Unpack

import numpy as np
import torch
from pyvinecopulib.core.extend import to_numpy
from tabicl import TabICLRegressor

from npcc.core.margin import ConditionalMargin, MarginOptions

if TYPE_CHECKING:
  from contextlib import AbstractContextManager


class _SharedNetwork:
  """A loaded network, the path it came from, and the lock passes hold.

  A lock cannot be copied or pickled, so a deep copy or a pickle carries the
  network alone and gets a lock of its own.
  """

  path: Path
  module: torch.nn.Module
  lock: threading.Lock

  def __init__(self, path: Path, module: torch.nn.Module) -> None:
    self.path = path
    self.module = module
    self.lock = threading.Lock()

  def __getstate__(self) -> tuple[Path, torch.nn.Module]:
    return self.path, self.module

  def __setstate__(self, state: tuple[Path, torch.nn.Module]) -> None:
    self.path, self.module = state
    self.lock = threading.Lock()


_networks: weakref.WeakValueDictionary[
  tuple[str, str, torch.dtype], _SharedNetwork
] = weakref.WeakValueDictionary()
_networks_lock = threading.Lock()


def _shared_network(regressor: TabICLRegressor) -> _SharedNetwork:
  """Return the network for ``regressor``'s settings, loading it on first use.

  It is loaded by TabICL's own loader, so its weights are the ones the
  regressor would load for itself, and moved to the regressor's device before
  any regressor is handed it, so one fitting on another thread never meets it
  half moved. Its key is what tells two networks apart: the checkpoint, the
  device, and the default dtype the module is built in.
  """
  if regressor.model_path is None:
    checkpoint = f"hub:{regressor.checkpoint_version}"
  else:
    checkpoint = str(Path(regressor.model_path).resolve())
  device = torch.device(regressor.device_)
  if device.type == "cuda" and device.index is None:
    device = torch.device("cuda", torch.cuda.current_device())
  key = (checkpoint, str(device), torch.get_default_dtype())
  with _networks_lock:
    network = _networks.get(key)
    if network is None:
      TabICLRegressor._load_model(regressor)
      regressor.model_.to(device)
      network = _SharedNetwork(regressor.model_path_, regressor.model_)
      _networks[key] = network
  return network


class SharedTabICLRegressor(TabICLRegressor):
  """A ``TabICLRegressor`` that shares its network with every other one.

  It takes ``TabICLRegressor``'s parameters unchanged, so its ``get_params``
  and everything keyed by them are those of the class it extends. Where
  TabICL would load its checkpoint, it takes the network loaded for its
  checkpoint, device and default dtype; every fit and prediction holds that
  network's lock.
  """

  network_: _SharedNetwork

  def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
    """Fit the regressor on the network shared by its settings.

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Training features.
    y : numpy.ndarray of shape (n_samples,)
        Training targets.

    Returns
    -------
    SharedTabICLRegressor
        This regressor, fitted.
    """
    self._resolve_device()
    # Held here as well as by the regressor, so the table cannot drop the
    # network between this lookup and the one `_load_model` makes inside.
    network = _shared_network(self)
    with network.lock:
      super().fit(X, y)
    return self

  def predict(
    self,
    X: np.ndarray,
    output_type: str | list[str] = "mean",
    alphas: list[float] | None = None,
  ) -> np.ndarray | dict[str, np.ndarray]:
    """Predict while holding the shared network's lock.

    Parameters
    ----------
    X : numpy.ndarray of shape (n_samples, n_features)
        Test features.
    output_type : str or list of str, default="mean"
        Forwarded to ``TabICLRegressor.predict``.
    alphas : list of float, optional
        Forwarded to ``TabICLRegressor.predict``.

    Returns
    -------
    numpy.ndarray or dict of str to numpy.ndarray
        What ``TabICLRegressor.predict`` returns.
    """
    with self._passes():
      return super().predict(X, output_type=output_type, alphas=alphas)

  def _load_model(self) -> None:
    """Take the shared network where TabICL would load the checkpoint."""
    self.network_ = _shared_network(self)
    self.model_path_ = self.network_.path
    self.model_ = self.network_.module

  def _passes(self) -> AbstractContextManager[object]:
    """The lock of the shared network, or none for weights of its own."""
    network: _SharedNetwork | None = self.__dict__.get("network_")
    return nullcontext() if network is None else network.lock

  def __getstate__(self) -> dict[str, object]:
    """TabICL's own state, without the network it reloads on unpickling."""
    state: dict[str, object] = super().__getstate__()
    state.pop("network_", None)
    return state


class TabICLBackend(ConditionalMargin):
  """Conditional margin using TabICL's quantile output.

  Parameters
  ----------
  model_kwargs : dict, optional
      Additional arguments passed to ``TabICLRegressor``.
  **margin : MarginOptions
      Forwarded to :class:`~npcc.core.margin.ConditionalMargin`.
  """

  #: TabICL drops a constant feature and cannot be fitted on none.
  requires_features = True

  model_: TabICLRegressor | None

  def __init__(
    self,
    *,
    model_kwargs: dict[str, Any] | None = None,
    **margin: Unpack[MarginOptions],
  ) -> None:
    super().__init__(**margin)
    self.model_kwargs = dict(model_kwargs or {})
    self.model_kwargs.setdefault("device", str(self._device))
    self.model_ = None

  def _fit_model(
    self,
    x: torch.Tensor,
    z: torch.Tensor,
  ) -> None:
    """Prepare TabICL for conditional prediction."""
    self.model_ = SharedTabICLRegressor(**self.model_kwargs)

    self.model_.fit(
      to_numpy(x),
      to_numpy(z),
    )

  def _predict_quantiles(
    self,
    x: torch.Tensor,
    alphas: torch.Tensor,
  ) -> torch.Tensor:
    """Predict one quantile table for a chunk of conditioning rows.

    TabICL documents ``(n_samples, n_quantiles)``, so the rows lead.
    """
    assert self.model_ is not None

    predicted = self.model_.predict(
      to_numpy(x),
      output_type="quantiles",
      alphas=alphas.tolist(),
    )
    return self._quantile_rows(predicted, x, levels_first=False)
