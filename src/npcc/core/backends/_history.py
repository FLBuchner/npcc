"""One-step in-context forecasters over a chronological history.

A forecaster's context is the case's own past rather than a set of training
cases, so a fitted :class:`OneStepMargin` keeps its whole series and answers
three questions of it:

- **Prediction at new rows.** ``pdf`` / ``cdf`` / ``icdf`` with ``x`` read each
  row as a scenario for the step after the last fitted row, ``T + 1``, given
  the most recent ``context_length`` rows.
- **Pseudo-observations at the fitted rows.** :meth:`OneStepMargin.fitted_cdf`
  is the prequential PIT series: row ``s`` is forecast from the rows before it
  alone, with its own known covariates as the query, and its response is read
  through that forecast. No row's response is ever in its own context, which is
  what makes a chronological backend's PITs usable as the next level's
  responses in any decomposition, chain rule or vine.
  :meth:`OneStepMargin.fitted_logpdf` reads the log density off the same
  forecasts, in the same passes.
- **Forecasts at fitted rows.** Inside :func:`~npcc.core.forecast_at`, a query
  row is the forecast of a fitted row ``s`` instead of ``T + 1``: the forecast
  its pseudo-observation was read from, here evaluated anywhere.

**The window of row s.** Rows ``s - context_length, ..., s - 1``, or every row
before ``s`` while ``s < context_length``. Its last ``pending_rows`` rows are
gaps, response and features alike, for a series whose responses are verified
only some steps after they are issued; and the forecast is made only when
the rest holds at least ``min_history`` observed responses. Missing slots are
NaN in the targets and features the model receives, and every call batches
windows of one length and one missing pattern, so a forecast does not depend
on which other windows shared its call.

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
``default_batch_size=ONE_STEP_BATCH_SIZE``, and accepts the keyword arguments
of :data:`~npcc.core.registry.ONE_STEP_KWARGS`. The subclass takes
``context_length`` without a default, and its ``_forecast_windows``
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

from npcc.core._crossfit import PIT_FOLDS
from npcc.core._forecast import active_rows
from npcc.core._quantile_table import QuantileTable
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
  missing too. Prediction at new rows, :meth:`fitted_cdf` and the window of a
  row are described in the module docstring.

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
  pending_rows : int, default=0
      Rows at the end of every window whose response is not yet known when
      the forecast is issued, such as yesterday's for a 24-hour forecast
      verified an hour after it is valid. They are gaps in the window, every
      feature included, since a pseudo-observation of that row is pending too.
  min_history : int, default=2
      Observed responses a window needs before its row is forecast. A row
      with fewer has no prequential value, so the next level is not fitted on
      forecasts from a near-empty context.
  **margin : MarginOptions
      Common margin settings. Leave ``n_quantiles`` and ``normal_limit`` at
      their defaults, since the levels are the model's own; ``native_levels``
      keeps a subset of them. Leave ``pit_folds`` at its default too: the
      fitted rows' readings are always prequential, never cross-fitted nor in
      sample.
      ``noise_feature_seed`` stays ``None``: a forecast's context is the
      series' own past, which an unconditional fit needs no auxiliary feature
      to read.
  """

  supports_missing_history = True

  _history: torch.Tensor
  _target: torch.Tensor
  #: The prequential readings, with the grid and ``eps`` they were read at.
  _prequential: (
    tuple[QuantileTableConfig, float, torch.Tensor, torch.Tensor] | None
  ) = None

  def __init__(
    self,
    *,
    model_path: str | Path,
    context_length: int,
    history_columns: int = 0,
    pending_rows: int = 0,
    min_history: int = 2,
    **margin: Unpack[MarginOptions],
  ) -> None:
    if margin.get("batch_size") is None:
      margin["batch_size"] = ONE_STEP_BATCH_SIZE
    super().__init__(**margin)
    if self.pit_folds != PIT_FOLDS:
      raise ValueError(
        f"{type(self).__name__} must keep pit_folds at its default "
        f"{PIT_FOLDS}; got {self.pit_folds}. A one-step forecaster "
        "reads every fitted row prequentially, from the rows before it."
      )
    if self.noise_feature_seed is not None:
      raise ValueError(
        f"{type(self).__name__} must keep noise_feature_seed at None; got "
        f"{self.noise_feature_seed}. A one-step forecaster's context is the "
        "series' own past, so an unconditional fit needs no auxiliary "
        "feature; fit it without x instead."
      )
    if type(context_length) is not int or context_length < 2:
      raise ValueError(
        f"context_length must be at least 2; got {context_length}"
      )
    for name, value in (
      ("history_columns", history_columns),
      ("pending_rows", pending_rows),
    ):
      if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value}")
    if (
      type(min_history) is not int
      or not 2 <= min_history <= context_length - pending_rows
    ):
      raise ValueError(
        "min_history must lie between 2 and context_length - pending_rows "
        f"= {context_length - pending_rows}; got {min_history}"
      )
    self.context_length = context_length
    self.history_columns = history_columns
    self.pending_rows = pending_rows
    self.min_history = min_history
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
    self._history = history
    self._target = target
    self._prequential = None
    # Prediction at new rows reads the most recent window alone.
    last, features = self._window(target.new_tensor([len(target)]).long())
    self._check_history(last[0].float(), features[0].float())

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

  def _window(
    self, rows: torch.Tensor, length: int | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The windows of ``rows``, pending slots masked, all of one length.

    ``length`` defaults to the window of the first row; every row must have
    at least that many rows before it.
    """
    if length is None:
      length = min(int(rows[0]), self.context_length)
    index = rows[:, None] + torch.arange(-length, 0, device=rows.device)
    targets = self._target[index]
    features = self._history[index]
    pending = min(self.pending_rows, length)
    if pending:
      targets[:, -pending:] = math.nan
      features[:, -pending:] = math.nan
    return targets, features

  def _observed_before(self, rows: torch.Tensor) -> torch.Tensor:
    """How many responses each row's window holds, pending slots excluded."""
    seen = torch.cat(
      (
        rows.new_zeros(1),
        self._target.isfinite().long().cumsum(0),
      )
    )
    start = (rows - self.context_length).clamp_min(0)
    stop = (rows - self.pending_rows).clamp_min(start)
    return seen[stop] - seen[start]

  def _predict_quantiles(
    self, x: torch.Tensor, alphas: torch.Tensor
  ) -> torch.Tensor:
    self._check_queries(x, self._history.shape[1])
    n = self._target.new_tensor([len(self._target)]).long()
    self._check_ready(n)
    target, history = self._window(n)
    # One window for every scenario: expanded, not copied, so an adapter can
    # recognize it as shared.
    return self._forecast_windows(
      target.float().expand(len(x), -1),
      history.float().expand(len(x), -1, -1),
      x,
    )

  def _check_ready(self, rows: torch.Tensor) -> None:
    n = len(self._target)
    if ((rows < 1) | (rows > n)).any():
      raise ValueError(
        f"forecast rows must lie between 1 and {n}, the step after the "
        f"series; got {rows.min().item()} to {rows.max().item()}"
      )
    short = rows[self._observed_before(rows) < self.min_history]
    if len(short):
      raise ValueError(
        f"{type(self).__name__} must have min_history={self.min_history} "
        f"observed responses in the window of every forecast row; row "
        f"{int(short[0])} has fewer"
      )

  def _predict_quantile_table(
    self,
    x: torch.Tensor,
    *,
    batch_size: int | None = None,
  ) -> QuantileTable:
    rows = active_rows()
    if rows is None:
      return super()._predict_quantile_table(x, batch_size=batch_size)
    self._check_fitted()
    if len(rows) != len(x):
      raise ValueError(
        f"forecast_at must name one row per query; got {len(rows)} rows "
        f"for {len(x)} queries"
      )
    rows = rows.to(x.device)
    self._check_ready(rows)
    quantiles = self._forecast_rows(
      rows, x, self._resolve_batch_size(batch_size)
    )
    return self._reconstruct(quantiles, self._native_levels(quantiles))

  def fitted_cdf(self) -> torch.Tensor:
    """Return the prequential PIT of every fitted row.

    Row ``s`` is forecast from its window, the rows before it that the module
    docstring describes, with row ``s``'s features as the query and its
    ``history_columns`` replaced by zero placeholders, and its response is
    read through that forecast. Rows after ``s``, and row ``s``'s own
    response, never reach the forecaster.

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
        or whose window holds fewer than ``min_history`` observed responses,
        is NaN.
    """
    return self._out_of_fold()[0].clone()

  def fitted_logpdf(self) -> torch.Tensor:
    """Return the prequential log density of every fitted row.

    Read off the forecast :meth:`fitted_cdf` reads each row's PIT off, in the
    same pass: the one-step-ahead log score of the series, on the scale of
    :meth:`pdf`.

    Returns
    -------
    torch.Tensor
        Log densities of shape ``(n,)``; NaN where :meth:`fitted_cdf` is.
    """
    return self._out_of_fold()[1].clone()

  def _out_of_fold(self) -> tuple[torch.Tensor, torch.Tensor]:
    self._check_fitted()
    cfg = self.quantile_table_config
    cached = self._prequential
    if cached is not None and cached[0] == cfg and cached[1] == self.eps:
      return cached[2], cached[3]

    target = self._target
    rows = torch.arange(len(target), device=target.device)
    cdf, logpdf = self._read_rows(rows)
    self._prequential = (cfg, self.eps, cdf, logpdf)
    return cdf, logpdf

  def prequential_at(
    self, rows: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the prequential PIT and log density of some fitted rows.

    The values :meth:`fitted_cdf` and :meth:`fitted_logpdf` give at
    ``rows``, read off the same forecasts, without forecasting the other
    rows. Only the rows forecast together change: the windows of ``rows``
    alone are batched, by length and missing slots.

    Parameters
    ----------
    rows : torch.Tensor
        Fitted rows, between 0 and ``n - 1``.

    Returns
    -------
    cdf, logpdf : torch.Tensor
        One value per row, in the order of ``rows``; NaN where
        :meth:`fitted_cdf` is.

    Raises
    ------
    RuntimeError
        If the margin has not been fitted.
    ValueError
        If a row lies outside the fitted series.
    """
    self._check_fitted()
    rows = torch.as_tensor(rows, device=self._target.device).long()
    n = len(self._target)
    if len(rows) and ((rows < 0) | (rows >= n)).any():
      raise ValueError(
        f"rows must lie between 0 and {n - 1}, the fitted rows; got "
        f"{rows.min().item()} to {rows.max().item()}"
      )
    return self._read_rows(rows)

  def _read_rows(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The prequential PIT and log density of ``rows``, NaN where not ready."""
    target = self._target
    ready = target[rows].isfinite() & (
      self._observed_before(rows) >= self.min_history
    )
    responses = self._response_transform.inverse(target)
    cdf = responses.new_full((len(rows),), math.nan)
    logpdf = responses.new_full((len(rows),), math.nan)
    fitted = rows[ready]
    if len(fitted):
      quantiles = self._forecast_rows(
        fitted, self._history[fitted], self.batch_size
      )
      table = self._reconstruct(quantiles, self._native_levels(quantiles))
      values = responses[fitted, None].to(quantiles)
      cdf[ready] = table.cdf(values).squeeze(1)
      logpdf[ready] = table.pdf(values).squeeze(1).log()
    return cdf, logpdf

  def _forecast_rows(
    self, rows: torch.Tensor, queries: torch.Tensor, batch_size: int
  ) -> torch.Tensor:
    """Forecast each row from its own window, at its own query.

    Rows of one window length and one missing pattern are batched together,
    ``batch_size`` windows a call, ordered by length; a row repeated with the
    same query is forecast once. The queries' ``history_columns`` become zero
    placeholders.
    """
    queries = queries.clone()
    if self.history_columns:
      queries[:, -self.history_columns :] = 0
    keys = torch.cat((rows[:, None].to(queries), queries), dim=1)
    distinct, inverse = torch.unique(keys, dim=0, return_inverse=True)
    rows, queries = distinct[:, 0].long(), distinct[:, 1:]

    observed = self._target.isfinite()
    lengths = rows.clamp_max(self.context_length)
    out: torch.Tensor | None = None
    for length in torch.unique(lengths).tolist():
      members = (lengths == length).nonzero().squeeze(1)
      index = rows[members, None] + torch.arange(-length, 0, device=rows.device)
      missing = ~observed[index]
      pending = min(self.pending_rows, length)
      if pending:
        missing[:, -pending:] = True
      _, group = torch.unique(missing, dim=0, return_inverse=True)
      order = group.argsort(stable=True)
      for same in members[order].split(group.bincount().tolist()):
        for chunk in same.split(batch_size):
          targets, features = self._window(rows[chunk], length)
          quantiles = self.forecast_windows(targets, features, queries[chunk])
          if out is None:
            out = quantiles.new_empty((len(rows), quantiles.shape[1]))
          out[chunk] = quantiles
    if out is None:
      raise ValueError("forecast rows must not be empty")
    return out[inverse.to(out.device)]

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
