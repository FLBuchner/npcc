"""Frozen TS-ICL forecasts with lead-local PIT conditioning."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import cast

import torch
from tsicl import TSICL

from npcc.core.sequence import NativeQuantiles, SequenceBackend, SequenceContext

_LEVELS = [i / 100 for i in range(1, 100)]


class _Forecaster(TSICL):
  """Apply A3 inside each effective model batch, after TS-ICL aligns history."""

  protected: int = 0

  def _predict_batch(self, **kwargs: object) -> torch.Tensor:
    count = self.protected
    if not count:
      return cast("torch.Tensor", super()._predict_batch(**kwargs))
    past = cast("torch.Tensor", kwargs["covar_c"])[:, :count]
    future = cast("torch.Tensor", kwargs["covar_t"])[:, :count]
    mean = past.mean(dim=2, keepdim=True)
    sd = past.std(dim=2, correction=0, keepdim=True)
    scale = torch.where(sd > 1e-6, sd, 1.0)
    normalized = (torch.cat((past, future), dim=2) - mean) / scale
    if not normalized.isfinite().all():
      raise ValueError("TSICLBackend must receive aligned finite PIT channels")
    seen = []

    def prepare(
      module: torch.nn.Module,
      args: tuple[object, ...],
      inputs: dict[str, torch.Tensor],
    ) -> tuple[tuple[object, ...], dict[str, torch.Tensor]]:
      cov = inputs["series_covar"].clone()
      if cov[:, :count].shape != normalized.shape:
        raise RuntimeError("TS-ICL changed its covariate layout")
      if module is self.forecaster:
        # Replace the full-window standardization before the asinh transform.
        cov[:, :count] = normalized
      else:
        # The regressor keeps the queried scores. Only the encoder gets zeros.
        cov[:, :count, -future.shape[2] :] = 0
      seen.append(module)
      return args, {**inputs, "series_covar": cov}

    net = self.forecaster
    with (
      net.register_forward_pre_hook(prepare, with_kwargs=True),
      net.encoder.register_forward_pre_hook(prepare, with_kwargs=True),
    ):
      result = super()._predict_batch(**kwargs)
    if seen != [net, net.encoder]:
      raise RuntimeError("TS-ICL did not execute both A3 input hooks")
    return cast("torch.Tensor", result)


class TSICLBackend(SequenceBackend):
  """Share one TS-ICL v2 model across margins and conditional PIT forecasts.

  Parameters
  ----------
  model_path : str or pathlib.Path, optional
      Local path to a trusted v2 checkpoint. Defaults to the model cache.
  allow_auto_download : bool, default=False
      Allow a missing checkpoint to be downloaded from Hugging Face.
  device : str or torch.device, optional
      CPU or CUDA inference device.
  batch_size : int, default=32
      Maximum number of independent sequences per forecast batch.
  """

  def __init__(
    self,
    *,
    model_path: str | Path | None = None,
    allow_auto_download: bool = False,
    device: str | torch.device | None = None,
    batch_size: int = 32,
  ) -> None:
    super().__init__(device=device, batch_size=batch_size)
    release = version("tsicl")
    if release != "0.3.1":
      raise RuntimeError(
        f"TSICLBackend requires tsicl==0.3.1 for A3; got {release}"
      )
    if self.device.type not in ("cpu", "cuda"):
      raise ValueError(
        f"TSICLBackend device must be CPU or CUDA; got {self.device}"
      )
    self._model_path = (
      None if model_path is None else Path(model_path).expanduser()
    )
    with torch.random.fork_rng(devices=[]):
      self._model = _Forecaster(
        model_path=self._model_path,
        allow_auto_download=allow_auto_download,
        precision="fp32",
        compile=False,
        backend="torch",
        cov_repair=False,
        nan_fill="batch",
        token_budget=None,
      )

  @property
  def identity(self) -> dict[str, object]:
    """Record the checkpoint and inference variant."""
    return {
      "backend": "tsicl",
      "version": "0.3.1",
      "model_path": str(self._model_path),
      "device": str(self.device),
      "precision": "fp32",
      "conditioning": "A3",
    }

  def _predict(self, context: SequenceContext, horizon: int) -> NativeQuantiles:
    model = self._model
    y = context.target_history
    if (
      horizon > model.max_target_length or y.shape[1] > model.max_context_length
    ):
      raise ValueError(
        f"TSICLBackend requires a single window within context {model.max_context_length} "
        f"and horizon {model.max_target_length}; got {y.shape[1]} and {horizon}"
      )
    count = 0
    x = context.known_covariates
    if context.conditioning_history is not None:
      assert context.queries is not None
      count = context.conditioning_history.shape[2]
      pit = torch.cat([context.conditioning_history, context.queries], dim=1)
      x = pit if x is None else torch.cat([pit, x], dim=2)

    # Equal counts let nan_fill="batch" keep the original timestamps without
    # randomly duplicating observations to match a longer neighboring row.
    observed = (~y.isnan()).sum(dim=1)
    values = y.new_empty(len(y), horizon, len(_LEVELS))
    model.protected = count
    try:
      for length in observed.unique():
        rows = observed == length
        target = y[rows].float()
        _, q = model.forecast(
          inputs=target,
          covars=None if x is None else x[rows].float(),
          prediction_length=horizon,
          batch_size=len(target),
          quantile_levels=_LEVELS,
          device=self.device,
          tta="none",
          squeeze_output=False,
        )
        expected = (len(target), 1, horizon, len(_LEVELS))
        if q.shape != expected:
          raise RuntimeError(
            f"TS-ICL quantiles must have shape {expected}; got {q.shape}"
          )
        values[rows] = q[:, 0].to(values)
    finally:
      model.protected = 0
    return NativeQuantiles(values, y.new_tensor(_LEVELS))
