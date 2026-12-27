"""The sealed days of the application: none is read before the go.

The application's results were computed on test days up to 2021-12-31. The
days from :data:`SEALED_FROM` on are kept for a confirmation run, whose
reading plan is fixed before any of them is seen. Until then no forecast,
score or summary of a sealed day may be computed, and the one place every
such number starts from, a station's cases
(:func:`~npcc.experiments.application.data.load_station`), refuses them.
So do the commands that read finished cells, should a sealed cell exist.

The go is given by setting the environment variable :data:`GO_VARIABLE` to
:data:`GO_VALUE` in the job that computes them, once the reading plan is
committed and the run is approved.
"""

from __future__ import annotations

import datetime as dt
import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  from collections.abc import Iterable

__all__ = [
  "GO_VALUE",
  "GO_VARIABLE",
  "SEALED_FROM",
  "check_dates",
  "check_unsealed",
  "unsealed",
]

#: The first sealed day, by initialization (issue) date.
SEALED_FROM = dt.date(2022, 1, 1)
#: The environment variable that gives the go.
GO_VARIABLE = "NPCC_A1_2022_GO"
#: Its value once the go is given.
GO_VALUE = "reading-plan-committed"


def unsealed() -> bool:
  """Whether the go for the sealed days is given in this process.

  Returns
  -------
  bool
      ``True`` when :data:`GO_VARIABLE` holds :data:`GO_VALUE`.
  """
  return os.environ.get(GO_VARIABLE) == GO_VALUE


def check_unsealed(last: dt.date, what: str) -> None:
  """Refuse a sealed day without the go.

  Parameters
  ----------
  last : datetime.date
      The last day that would be read.
  what : str
      What would read it, for the message.

  Raises
  ------
  ValueError
      If ``last`` is on or after :data:`SEALED_FROM` and the go is not
      given.
  """
  if last >= SEALED_FROM and not unsealed():
    raise ValueError(
      f"{what} must not read a day from {SEALED_FROM.isoformat()} on before "
      f"the go: set {GO_VARIABLE}={GO_VALUE} only once the reading plan is "
      f"committed and the run is approved; got a day up to "
      f"{last.isoformat()}"
    )


def check_dates(days: Iterable[object] | np.ndarray, what: str) -> None:
  """Refuse a sealed day among ``days`` without the go.

  Parameters
  ----------
  days : array-like
      Dates or times, anything :func:`numpy.asarray` reads as
      ``datetime64``; an empty one passes.
  what : str
      What would read them, for the message.

  Raises
  ------
  ValueError
      As :func:`check_unsealed`.
  """
  values = np.asarray(days, dtype="datetime64[D]")
  if values.size:
    check_unsealed(values.max().astype(dt.date), what)
