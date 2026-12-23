"""Shared history checks for one-step in-context forecasters."""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import Unpack

import torch

from npcc.core.margin import (
  ConditionalMargin,
  MarginOptions,
  QuantileTableConfig,
)
from npcc.core.registry import ONE_STEP_BATCH_SIZE


class OneStepMargin(ConditionalMargin):
  """Predict one step from a fitted window or a batch of independent windows."""

  _history: torch.Tensor
  _target: torch.Tensor

  def __init__(
    self,
    *,
    model_path: str | Path,
    context_length: int = 256,
    history_columns: int = 0,
    **margin: Unpack[MarginOptions],
  ) -> None:
    if margin.get("batch_size") is None:
      margin["batch_size"] = ONE_STEP_BATCH_SIZE
    super().__init__(**margin)
    if type(context_length) is not int or context_length < 2:
      raise ValueError(
        f"context_length must be at least 2; got {context_length}"
      )
    if type(history_columns) is not int or history_columns < 0:
      raise ValueError(
        f"history_columns must be nonnegative; got {history_columns}"
      )
    self.context_length = context_length
    self.history_columns = history_columns
    self.model_path = Path(model_path).expanduser().resolve()

  def _check_grid(self) -> None:
    cfg = self.quantile_table_config
    default = QuantileTableConfig()
    if (
      cfg.n_quantiles != default.n_quantiles
      or cfg.normal_limit != default.normal_limit
    ):
      raise ValueError(
        f"{type(self).__name__} must use its native levels. Leave n_quantiles and "
        "normal_limit at their defaults."
      )

  def _fit_model(self, x: torch.Tensor, z: torch.Tensor) -> None:
    history = x[-self.context_length :].detach().float()
    target = z[-self.context_length :].detach().float()
    self._check_history(target, history)
    self._history = history.clone()
    self._target = target.clone()

  def _check_history(self, target: torch.Tensor, history: torch.Tensor) -> None:
    if self.history_columns > history.shape[-1]:
      raise ValueError(
        f"history_columns must be at most {history.shape[-1]}; got {self.history_columns}"
      )
    available = target.isfinite()
    if (
      target.isinf().any()
      or history.isinf().any()
      or (available & history.isnan().any(-1)).any()
    ):
      raise ValueError(
        f"{type(self).__name__} must receive finite features at observed history rows and no infinities"
      )
    if (available.sum(-1) < 2).any():
      raise ValueError(
        f"{type(self).__name__} must have at least two finite history rows"
      )

  def _check_queries(self, x: torch.Tensor, width: int) -> None:
    if x.shape[1] != width or not x.isfinite().all():
      raise ValueError(
        f"{type(self).__name__} must receive {width} finite features per query"
      )
    if self.history_columns and torch.count_nonzero(
      x[:, -self.history_columns :]
    ):
      raise ValueError(
        f"{type(self).__name__} must receive zero placeholders for history_columns"
      )

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    self._check_queries(x, self._history.shape[1])
    return self._forecast_windows(
      self._target.expand(len(x), -1),
      self._history.expand(len(x), -1, -1),
      x,
    )

  def forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    """Forecast one aligned batch without changing the fitted history.

    Parameters
    ----------
    targets : torch.Tensor
        Modeled responses of shape (b, l). Group windows with the same
        missing slots so that padding cannot depend on batch composition.
    features : torch.Tensor
        Historical features of shape (b, l, p).
    queries : torch.Tensor
        Next-step features of shape (b, p), with zeros for past-only slots.

    Returns
    -------
    torch.Tensor
        Native quantiles on the modeled scale, one row per window.
    """
    self._check_grid()
    if (
      targets.ndim != 2
      or not len(targets)
      or features.ndim != 3
      or features.shape[:2] != targets.shape
      or queries.shape != (len(targets), features.shape[2])
    ):
      raise ValueError(
        f"{type(self).__name__} must receive aligned (b, l), (b, l, p), (b, p) "
        f"windows; got {targets.shape}, {features.shape}, {queries.shape}"
      )
    target = self._prep(targets[:, -self.context_length :]).detach().float()
    history = self._prep(features[:, -self.context_length :]).detach().float()
    query = self._prep(queries)
    self._check_history(target, history)
    self._check_queries(query, history.shape[2])
    if (target.isnan() != target[:1].isnan()).any():
      raise ValueError(
        f"{type(self).__name__} must receive windows with matching missing slots"
      )
    return self._forecast_windows(target, history, query)

  @abstractmethod
  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    """Evaluate prepared histories and return quantiles on query placement."""
