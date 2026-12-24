"""Synthetic finished cells, laid out as ``npcc-study`` writes them.

:func:`write_cell` writes one cell's folder from each arm's pointwise log
ratios -- one row per mixture member and test point -- and derives its
``scores`` from them as the runner does, so the two tables agree.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

Ratios = tuple[np.ndarray, np.ndarray]


def _log_mean_exp(values: np.ndarray) -> np.ndarray:
  top = values.max(axis=0)
  return top + np.log(np.exp(values - top).mean(axis=0))


def cell_key(axes: Mapping[str, object]) -> str:
  """The runner's key of a cell with these axes."""
  head = (
    f"{axes['setting']}__{axes['dgp']}__d{axes['d']}__n{axes['n']}__"
    f"{axes['backend']}"
  )
  if axes["setting"] == "forecasting":
    return (
      f"{head}__L{axes['context_length']}__{axes['native_levels']}__"
      f"r{axes['rep']}"
    )
  return f"{head}__pf{axes['pit_folds']}__r{axes['rep']}"


def write_cell(
  out: Path,
  arms: Mapping[tuple[str, str], Ratios],
  *,
  done: bool = True,
  seconds: float = 10.0,
  device: str = "fake",
  pit_sd: float = 0.289,
  points: Mapping[str, np.ndarray] | None = None,
  pending: Sequence[tuple[str, str]] = (),
  arm_timing: bool = False,
  **changes: object,
) -> str:
  """Write one finished cell under ``out/cells`` and return its key.

  Parameters
  ----------
  out : pathlib.Path
      The study's output directory.
  arms : mapping
      ``(decomposition, copula_backend)`` to the joint and copula log
      ratios, each ``(k, m)``.
  done : bool, default=True
      Whether to write the ``DONE`` marker.
  seconds : float, default=10.0
      The cell's wall time, split over two timing rows.
  device : str, default="fake"
      The device every timing row ran on.
  pit_sd : float, default=0.289
      The spread of every variable's training transforms.
  points : mapping of str to numpy.ndarray, optional
      Extra columns of the ``points`` table.
  pending : sequence of (str, str), default=()
      ``(decomposition, copula_backend)`` of arms left pending; given, the
      cell holds an ``arms`` table listing them beside its done arms.
  arm_timing : bool, default=False
      Whether to time each arm's fit and evaluation, 10 s each.
  **changes : object
      Axes overriding the defaults.

  Returns
  -------
  str
      The cell's key.
  """
  axes: dict[str, object] = {
    "setting": "iid",
    "dgp": "vine",
    "d": 3,
    "n": 500,
    "backend": "tabpfn-quantiles",
    "pit_folds": 5,
  }
  axes.update({k: v for k, v in changes.items() if k != "rep"})
  axes["rep"] = changes.get("rep", 0)
  key = cell_key(axes)
  row = {"cell": key, **axes}
  folder = out / "cells" / key
  folder.mkdir(parents=True, exist_ok=True)
  m = next(iter(arms.values()))[0].shape[1]
  scores, pointwise = [], []
  for (decomposition, copula_backend), (joint, copula) in arms.items():
    k = joint.shape[0]
    for size in (m // 2, m):
      for kk in range(1, k + 1):
        for metric, ratios in (("kl", joint), ("copula_kl", copula)):
          head = _log_mean_exp(ratios[:kk])[:size]
          scores.append(
            {
              **row,
              "decomposition": decomposition,
              "copula_backend": copula_backend,
              "k": kk,
              "metric": metric,
              "n_test": size,
              "value": float(-head.mean()),
              "se": float(head.std(ddof=1) / math.sqrt(size)),
            }
          )
    pointwise.append(
      pd.DataFrame(
        {
          "cell": key,
          "decomposition": decomposition,
          "copula_backend": copula_backend,
          "member": np.repeat(np.arange(k), m),
          "test_index": np.tile(np.arange(m), k),
          "log_ratio": joint.reshape(-1),
          "copula_log_ratio": copula.reshape(-1),
        }
      )
    )
  d = cast("int", axes["d"])
  tables = {
    "cells": pd.DataFrame([{**row, "kind": axes["dgp"], "n_test": m}]),
    "pits": pd.DataFrame(
      [{**row, "variable": j, "rows": 10, "sd": pit_sd} for j in range(d)]
    ),
    "scores": pd.DataFrame(scores),
    "timing": pd.DataFrame(
      [
        {
          **row,
          "step": step,
          "decomposition": None,
          "regressions": 1,
          "seconds": seconds / 2,
          "device_name": device,
          "gpu_peak_alloc_mb": 100.0 * (i + 1),
          "rss_mb": 50.0,
        }
        for i, step in enumerate(("margin_fit", "copula_data"))
      ]
      + [
        {
          **row,
          "step": step,
          "decomposition": dec,
          "copula_backend": cb,
          "regressions": 1,
          "seconds": 10.0,
          "device_name": device,
          "gpu_peak_alloc_mb": 100.0,
          "rss_mb": 50.0,
        }
        for dec, cb in (arms if arm_timing else ())
        for step in ("copula_fit", "copula_eval")
      ]
    ),
    "pointwise": pd.concat(pointwise, ignore_index=True),
    **(
      {
        "arms": pd.DataFrame(
          [
            {**row, "decomposition": dec, "copula_backend": cb, "status": st}
            for (dec, cb), st in [
              *((arm, "done") for arm in arms),
              *((arm, "pending") for arm in pending),
            ]
          ]
        )
      }
      if pending
      else {}
    ),
    "points": pd.DataFrame(
      {"cell": key, "test_index": np.arange(m), **(points or {})}
    ),
  }
  for name, frame in tables.items():
    frame.to_parquet(folder / f"{name}.parquet", index=False)
  if done:
    (folder / "DONE").write_text("")
  return key
