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

Every fitted regressor shares one copy of the network weights per
checkpoint, device and dtype; see :class:`SharedTabICLRegressor`.

This backend requires the ``tabicl`` optional dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

import torch
from pyvinecopulib.core.extend import to_numpy
from tabicl import TabICLRegressor

from npcc.core.margin import ConditionalMargin, MarginOptions

if TYPE_CHECKING:
  from tabicl._model.tabicl import TabICL

#: The network each (checkpoint, device, dtype) loads once, with the path
#: it was loaded from. It is read-only after load: TabICL is never
#: fine-tuned, runs every forward in eval mode under ``torch.no_grad``, and
#: keeps whatever differs between fits (context rows, preprocessing,
#: ensemble members, inference settings) on the regressor rather than on
#: the module.
_NETWORKS: dict[tuple[str, str, torch.dtype], tuple[Path, TabICL]] = {}


class SharedTabICLRegressor(TabICLRegressor):
  """A ``TabICLRegressor`` that shares its network with every other one.

  ``TabICLRegressor.fit`` loads the checkpoint into a fresh module, about
  113 MB, so a vine of a few hundred fitted pairs holds as many copies of the
  same weights. This subclass takes the module from a process-wide cache
  keyed by the checkpoint, the device and the default dtype instead, and
  loads it only the first time a key is seen. Different checkpoints,
  devices or dtypes never share a module.

  **Invariant.** Sharing is sound because the module is read-only after
  load. What a forward pass does write on it is per call: each of its
  inference managers is reconfigured from the calling regressor's own
  ``inference_config_`` before every pass, and its rotary-embedding cache
  holds position-by-frequency products, one row per feature position up to
  the widest table seen, that are the same whoever computed them.
  Reconfiguring and running are not one atomic step, so the regressors
  sharing a module must be called from one thread, one call at a time, as a
  vine's fits and predictions are.

  It takes ``TabICLRegressor``'s parameters unchanged, so its ``get_params``
  and everything keyed by them are those of the class it extends.
  """

  def _load_model(self) -> None:
    """Point ``model_`` at the cached network, loading it on a miss."""
    key = self._network_key()
    cached = _NETWORKS.get(key)
    if cached is None:
      super()._load_model()
      self.model_.to(self.device_)
      cached = _NETWORKS[key] = (self.model_path_, self.model_)
    self.model_path_, self.model_ = cached

  def _network_key(self) -> tuple[str, str, torch.dtype]:
    """The checkpoint, device and dtype a loaded network is valid for."""
    if self.model_path is None:
      checkpoint = f"hub:{self.checkpoint_version}"
    else:
      checkpoint = str(Path(self.model_path).resolve())
    device = torch.device(self.device_)
    if device.type == "cuda" and device.index is None:
      device = torch.device("cuda", torch.cuda.current_device())
    return checkpoint, str(device), torch.get_default_dtype()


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
