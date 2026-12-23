"""One-step in-context forecasters over a chronological history.

A forecaster's context is the case's own past rather than a set of training
cases, so a fitted :class:`OneStepMargin` keeps its whole series and answers
two questions of it:

- **Prediction at new rows.** ``pdf`` / ``cdf`` / ``icdf`` with ``x`` read each
  row as a scenario for the step after the last fitted row, ``T + 1``, given
  the most recent ``context_length`` rows.
- **Pseudo-observations at the fitted rows.** :meth:`OneStepMargin.fitted_cdf`
  is the prequential PIT series: row ``s`` is forecast from the rows before it
  alone, with its own known covariates as the query, and its response is read
  through that forecast. No row's response is ever in its own context, which is
  what makes a chronological backend's PITs usable as the next level's
  responses in any decomposition, chain rule or vine.

**Adding a forecaster.** A third adapter is one subclass and one registry
line. The subclass implements two members:

- ``_native_levels(x)`` returns the model's fixed probability levels as a
  tensor like ``x``, after ``self._check_grid()``. It must not load weights:
  read them from a constant or the checkpoint's metadata.
- ``_forecast_windows(targets, features, queries)`` maps prepared ``float32``
  windows ``(b, l)``, ``(b, l, p)`` and queries ``(b, p)`` to one row of native
  quantiles per window on the modeled scale, through
  ``self._quantile_rows(q, queries, levels_first=...)``. Every window in a call
  has the same missing slots, and the trailing ``history_columns`` of each
  query are zero placeholders for features the model must treat as unknown.

The registry line in :mod:`npcc.core.registry` names the adapter with
``supports_missing_history=True``, ``requires_chronological_history=True`` and
``default_batch_size=ONE_STEP_BATCH_SIZE``, and accepts the ``model_path``,
``context_length`` and ``history_columns`` keyword arguments. The subclass
takes ``context_length`` without a default, and its ``_forecast_windows``
refuses a window longer than the model's own maximum rather than truncate it. Weights load once
per checkpoint, modification time and device, behind a lock, as in the TimesFM
and TS-ICL adapters.
"""

from __future__ import annotations

import math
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
  """Forecast one step ahead from a chronological history.

  Fit rows are time steps, oldest first, on a regular clock. A step whose
  response is not observed stays in the series as a row with a missing
  response, so that every window keeps its spacing; its features may be
  missing too. Prediction at new rows and :meth:`fitted_cdf` are described in
  the module docstring.

  Parameters
  ----------
  model_path : str or pathlib.Path
      The local checkpoint.
  context_length : int
      Maximum number of past rows in one forecast's context. It has no
      default: the window is a modeling choice, and a model refuses one longer
      than its own maximum rather than truncate it.
  history_columns : int, default=0
      Trailing features observed only in the past. A query carries zero
      placeholders for them.
  **margin : MarginOptions
      Common margin settings. Leave the probability grid at its defaults.
  """

  supports_missing_history = True

  _history: torch.Tensor
  _target: torch.Tensor
  _prequential: tuple[QuantileTableConfig, float, torch.Tensor] | None = None

  def __init__(
    self,
    *,
    model_path: str | Path,
    context_length: int,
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
    # Kept at full precision: a window reaches the model in float32, but a
    # fitted row's query is read like a new row's, from float64 features.
    history = x.detach().clone()
    target = z.detach().clone()
    self._check_history(target.float(), history.float())
    # Prediction at new rows reads the most recent window alone.
    window = self.context_length
    self._check_history(target[-window:].float(), history[-window:].float())
    self._history = history
    self._target = target
    self._prequential = None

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
    window = self.context_length
    self._check_queries(x, self._history.shape[1])
    return self._forecast_windows(
      self._target[-window:].float().expand(len(x), -1),
      self._history[-window:].float().expand(len(x), -1, -1),
      x,
    )

  def fitted_cdf(self) -> torch.Tensor:
    """Return the prequential PIT of every fitted row.

    Row ``s`` is forecast from at most ``context_length`` rows before it, with
    row ``s``'s features as the query and its ``history_columns`` replaced by
    zero placeholders, and its response is read through that forecast. Rows
    after ``s``, and row ``s``'s own response, never reach the forecaster.

    Windows are batched by length and missing slots, the grouping
    :meth:`forecast_windows` requires, so a value does not depend on
    ``batch_size`` or on which other rows were fitted beside it. Each group of
    windows is one pass per ``batch_size`` windows; the warm-up rows, whose
    windows are shorter than ``context_length``, are one short pass each.

    Returns
    -------
    torch.Tensor
        Probabilities of shape ``(n,)``, on the scale of :meth:`cdf`, in
        ``float64`` on this margin's device. A row whose response is missing,
        or whose window holds fewer than two observed responses, is NaN.
    """
    self._check_fitted()
    cfg = self.quantile_table_config
    cached = self._prequential
    if cached is not None and cached[0] == cfg and cached[1] == self.eps:
      return cached[2].clone()

    target = self._target
    n = target.shape[0]
    window = self.context_length
    observed = target.isfinite()
    seen = torch.cat(
      (observed.new_zeros(1, dtype=torch.long), observed.cumsum(0))
    )
    rows = torch.arange(n, device=target.device)
    start = (rows - window).clamp_min(0)
    ready = observed & (seen[rows] - seen[start] >= 2)

    responses = self._response_transform.inverse(target)
    out = torch.full_like(responses, math.nan)

    short = rows[ready & (rows < window)]
    for s in short.tolist():
      self._prequential_cdf(out, responses, short.new_tensor([s]), s)

    full = rows[ready & (rows >= window)]
    if len(full):
      gaps = (~observed).to(torch.uint8)
      missing = gaps.unfold(0, window, 1)[full - window]
      _, group = torch.unique(missing, dim=0, return_inverse=True)
      order = group.argsort(stable=True)
      sizes = group.bincount().tolist()
      for members in full[order].split(sizes):
        for chunk in members.split(self.batch_size):
          self._prequential_cdf(out, responses, chunk, window)

    self._prequential = (cfg, self.eps, out)
    return out.clone()

  def _prequential_cdf(
    self,
    out: torch.Tensor,
    responses: torch.Tensor,
    rows: torch.Tensor,
    length: int,
  ) -> None:
    """Forecast ``rows`` from their last ``length`` rows and fill ``out``."""
    index = rows[:, None] + torch.arange(-length, 0, device=rows.device)
    queries = self._history[rows].clone()
    if self.history_columns:
      queries[:, -self.history_columns :] = 0
    quantiles = self.forecast_windows(
      self._target[index], self._history[index], queries
    )
    table = self._reconstruct(quantiles, self._native_levels(quantiles))
    out[rows] = table.cdf(responses[rows, None].to(quantiles)).squeeze(1)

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
  def _native_levels(self, x: torch.Tensor) -> torch.Tensor:
    """Return the model's fixed probability levels without loading it."""

  @abstractmethod
  def _forecast_windows(
    self, targets: torch.Tensor, features: torch.Tensor, queries: torch.Tensor
  ) -> torch.Tensor:
    """Evaluate prepared histories and return quantiles on query placement."""
