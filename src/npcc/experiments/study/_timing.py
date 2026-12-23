"""Wall-clock timing of a cell's steps, one tidy row per step."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from time import perf_counter

import torch

from npcc.experiments._study import memory_usage, reset_gpu_peaks

__all__ = ["StepTimer"]


class StepTimer:
  """Times the steps of one cell and keeps a row for each.

  A step is timed by wall clock between two device synchronizations, so on
  a GPU the time includes the kernels the step launched rather than only
  their launch. Each row also carries the device's name, the GPU's peak
  allocation over the step and the process's resident memory after it. The
  peak is the process's, so with several cells running in threads it may
  include another cell's allocations.

  Parameters
  ----------
  device : torch.device
      The device the cell computes on.
  labels : mapping of str to object
      Columns every row carries, the cell's axes.
  """

  def __init__(
    self, device: torch.device, labels: Mapping[str, object]
  ) -> None:
    self.device = device
    self.labels = dict(labels)
    self.rows: list[dict[str, object]] = []
    self.device_name = (
      torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )

  def _sync(self) -> None:
    if self.device.type == "cuda":
      torch.cuda.synchronize(self.device)

  @contextmanager
  def step(
    self,
    step: str,
    *,
    decomposition: str | None = None,
    copula_backend: str | None = None,
    member: int | None = None,
    variable: int | None = None,
    k: int | None = None,
    regressions: int | None = None,
  ) -> Iterator[None]:
    """Time the block as one step; a block that raises leaves no row.

    Parameters
    ----------
    step : str
        The step's name.
    decomposition : str, or None, optional
        The copula estimator's decomposition, for a copula step.
    copula_backend : str, or None, optional
        The copula estimator's backend, for a copula step.
    member : int, or None, optional
        The mixture member, 0-based, for a per-member step.
    variable : int, or None, optional
        The variable, 0-based, for a per-margin step.
    k : int, or None, optional
        The mixture size, for a step on the mixture of the first ``k``
        members.
    regressions : int, or None, optional
        The distributional regressions the step fits on all its rows; the
        cross-fitting refits are not counted.

    Yields
    ------
    None
        Control, for the block being timed.
    """
    self._sync()
    reset_gpu_peaks()
    start = perf_counter()
    yield
    self._sync()
    seconds = perf_counter() - start
    memory = memory_usage()
    self.rows.append(
      {
        **self.labels,
        "step": step,
        "decomposition": decomposition,
        "copula_backend": copula_backend,
        "member": member,
        "variable": variable,
        "k": k,
        "regressions": regressions,
        "seconds": seconds,
        "device": str(self.device),
        "device_name": self.device_name,
        "gpu_peak_alloc_mb": memory["gpu_peak_alloc_mb"],
        "rss_mb": memory["rss_mb"],
      }
    )
