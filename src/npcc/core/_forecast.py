"""The fitted rows a chronological backend reads its queries at.

A chronological backend fitted on a series of ``n`` rows answers a query as a
forecast of the step after the series, row ``n``. :func:`forecast_at` moves
that step, query row by query row, to any row of the fitted series: query row
``i`` is then the one-step forecast of fitted row ``rows[i]``, issued from the
rows before it alone, which is the forecast that row's prequential
pseudo-observation and log density were read from. One fit therefore serves
every forecast origin of a test period.

The rows travel beside the queries rather than in a signature, because the
evaluation cascades -- the vine's, inherited from pyvinecopulib, and the
distribution's -- thread only ``x`` down to the backends. They are row-aligned
with every query those cascades build, since each evaluates all its points at
once; the one cascade that splits its points, the mixture's draw, restricts
the rows with :func:`restricted_rows` as it splits them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch

__all__ = ["active_rows", "forecast_at", "restricted_rows"]

_ROWS: ContextVar[torch.Tensor | None] = ContextVar(
  "forecast_rows", default=None
)


@contextmanager
def forecast_at(
  rows: Sequence[int] | np.ndarray | torch.Tensor,
) -> Iterator[None]:
  """Read every query as a one-step forecast of a fitted row.

  Inside the block, a chronological backend -- a
  :class:`~npcc.core.backends._history.OneStepMargin`, wherever it sits: a
  margin, a chain factor or a pair-copula direction -- reads query row ``i``
  as the forecast of fitted row ``rows[i]``, from at most ``context_length``
  rows before it. Row ``n``, one past the last fitted row, is the step after
  the series, which is what a query outside the block forecasts. The
  queries' past-only ``history_columns`` are replaced by zero placeholders,
  so a fitted row's covariates can be passed as they are. Other backends
  ignore the block.

  Every call inside the block must evaluate exactly ``len(rows)`` points, one
  per row, in that order: draw ``len(rows)`` samples, or evaluate a density
  at ``len(rows)`` points.

  Parameters
  ----------
  rows : sequence of int
      The fitted row each query forecasts, between 1 and ``n``. Repeat a row
      to draw several scenarios of it.

  Yields
  ------
  None
      The block runs with the rows in effect.

  Raises
  ------
  ValueError
      If ``rows`` is not one-dimensional.
  """
  values = torch.as_tensor(np.asarray(rows), dtype=torch.long).cpu()
  if values.ndim != 1:
    raise ValueError(
      f"rows must be one-dimensional, one fitted row per query; got shape "
      f"{tuple(values.shape)}"
    )
  token = _ROWS.set(values)
  try:
    yield
  finally:
    _ROWS.reset(token)


def active_rows() -> torch.Tensor | None:
  """The rows :func:`forecast_at` set, or ``None`` outside it.

  Returns
  -------
  torch.Tensor or None
      One fitted row per query, as CPU ``int64``.
  """
  return _ROWS.get()


@contextmanager
def restricted_rows(mask: torch.Tensor) -> Iterator[None]:
  """Keep only the rows of the points a caller evaluates on its own.

  A no-op outside :func:`forecast_at`.

  Parameters
  ----------
  mask : torch.Tensor
      Boolean, one entry per active row: the points the block evaluates.

  Yields
  ------
  None
      The block runs with the selected rows in effect.
  """
  rows = _ROWS.get()
  if rows is None:
    yield
    return
  token = _ROWS.set(rows[mask.cpu()])
  try:
    yield
  finally:
    _ROWS.reset(token)
