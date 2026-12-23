"""Read finished cells from study output directories, without writing there.

A study's output directory holds one folder per cell under ``cells/``, its
row tables written first and a ``DONE`` marker last
(:func:`~npcc.experiments._study.sweep`). :func:`collect` reads the row
tables of every folder that has its marker, from any number of directories
-- the parts of one study run on different machines -- and stacks them. A
cell found in two directories is the same cell, computed from the same
seeds, so the first directory's copy is kept and the others are listed.

Nothing is written under an input directory, so a directory a running job
is still filling can be read as it is: a cell without its marker is
skipped, and a later collection picks it up.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from npcc.experiments._study import read_table

__all__ = [
  "MIN_ESS_SHARE",
  "Collected",
  "collect",
  "log_mean_exp",
  "pointwise_masses",
  "pointwise_pairs",
]

logger = logging.getLogger(__name__)

#: The row tables a simulation study's cell holds
#: (:data:`~npcc.experiments.study.runner.TABLES`).
STUDY_TABLES: tuple[str, ...] = ("cells", "pits", "members", "scores", "timing")


@dataclass
class Collected:
  """The finished cells of one or more output directories.

  Attributes
  ----------
  tables : dict of str to pandas.DataFrame
      Each row table stacked over the cells, empty when no cell has it.
  sources : pandas.DataFrame
      One row per cell kept: ``cell``, its key, and ``source``, the
      directory it was read from.
  duplicates : list of str
      Keys found in more than one directory; the first copy is kept.
  fmt : str
      The cells' table format.
  """

  tables: dict[str, pd.DataFrame]
  sources: pd.DataFrame
  duplicates: list[str] = field(default_factory=list)
  fmt: str = "parquet"

  def cell_dir(self, key: str) -> Path:
    """The folder a kept cell was read from.

    Parameters
    ----------
    key : str
        The cell's key.

    Returns
    -------
    pathlib.Path
        ``<source>/cells/<key>``.
    """
    row = self.sources.loc[self.sources["cell"] == key, "source"]
    return Path(str(row.iloc[0])) / "cells" / key


def collect(
  dirs: Sequence[Path],
  tables: Sequence[str] = STUDY_TABLES,
  fmt: str = "parquet",
) -> Collected:
  """Stack the row tables of every finished cell under ``dirs``.

  Parameters
  ----------
  dirs : sequence of pathlib.Path
      Output directories, each with a ``cells`` folder; earlier ones win a
      key found twice.
  tables : sequence of str, optional
      The row tables to read from each cell.
  fmt : str, default="parquet"
      The cells' table format.

  Returns
  -------
  Collected
      The stacked tables and where each cell came from.

  Raises
  ------
  FileNotFoundError
      If a directory has no ``cells`` folder.
  """
  seen: dict[str, Path] = {}
  duplicates: list[str] = []
  parts: dict[str, list[pd.DataFrame]] = {name: [] for name in tables}
  for root in dirs:
    cells = Path(root) / "cells"
    if not cells.is_dir():
      raise FileNotFoundError(
        f"an output directory must hold a cells folder; got {root}"
      )
    for cell_dir in sorted(cells.iterdir()):
      if not (cell_dir / "DONE").exists():
        continue
      key = cell_dir.name
      if key in seen:
        duplicates.append(key)
        continue
      seen[key] = Path(root)
      for name in tables:
        frame = read_table(cell_dir / name, fmt)
        if not frame.empty:
          parts[name].append(frame)
  if duplicates:
    logger.warning(
      "%d cells found in more than one directory; kept the first copy",
      len(duplicates),
    )
  stacked = {
    name: pd.concat(frames, ignore_index=True).infer_objects()
    if frames
    else pd.DataFrame()
    for name, frames in parts.items()
  }
  sources = pd.DataFrame(
    {"cell": list(seen), "source": [str(p) for p in seen.values()]}
  )
  return Collected(stacked, sources, duplicates, fmt)


def log_mean_exp(values: np.ndarray) -> np.ndarray:
  """The log of the mean of ``exp(values)`` over the first axis, stably.

  Parameters
  ----------
  values : numpy.ndarray, shape (k, m)
      Log values, one row per mixture member.

  Returns
  -------
  numpy.ndarray, shape (m,)
      The log of the equal-weight mixture; ``-inf`` where every member is.
  """
  top = values.max(axis=0)
  safe = np.where(np.isfinite(top), top, 0.0)
  with np.errstate(divide="ignore"):
    return safe + np.log(np.exp(values - safe).mean(axis=0))


#: The pointwise columns of the two divergences.
_RATIOS: dict[str, str] = {"kl": "log_ratio", "copula_kl": "copula_log_ratio"}


def _arm_ratios(
  pointwise: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
  """Each arm's full-mixture log ratios, by (decomposition, copula backend)."""
  arms: dict[tuple[str, str], dict[str, np.ndarray]] = {}
  ordered = pointwise.sort_values(["member", "test_index"])
  for names, frame in ordered.groupby(
    ["decomposition", "copula_backend"], sort=True
  ):
    k = int(frame["member"].max()) + 1
    arms[(str(names[0]), str(names[1]))] = {
      metric: log_mean_exp(frame[column].to_numpy(dtype=float).reshape(k, -1))
      for metric, column in _RATIOS.items()
    }
  return arms


def pointwise_pairs(collected: Collected) -> pd.DataFrame:
  """Paired differences within each cell, with their test-point errors.

  Two arms of one cell are scored on the same test points, so the
  difference of their divergences is the mean of a pointwise difference,
  and its standard error over the points is the error of one replicate.
  Every arm is paired with the independence copula, and each chain with the
  vine of the same copula backend.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``pointwise`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per cell, pair and metric: ``cell``, ``arm_a`` and ``arm_b``
      as ``decomposition:copula_backend``, ``metric``, ``n_test``,
      ``diff_mean`` -- the divergence of ``a`` less that of ``b`` -- and
      ``diff_se``. Empty when no cell has a ``pointwise`` table.
  """
  rows: list[dict[str, object]] = []
  for key in collected.sources["cell"]:
    pointwise = read_table(
      collected.cell_dir(str(key)) / "pointwise", collected.fmt
    )
    if pointwise.empty:
      continue
    arms = _arm_ratios(pointwise)
    pairs = [
      (a, b)
      for a in arms
      for b in arms
      if (b[0] == "independence" and a[0] != "independence")
      or (a[0] == "chain" and b[0] == "vine" and a[1] == b[1])
    ]
    for a, b in pairs:
      for metric in _RATIOS:
        # KL(a) - KL(b) is the mean of the log ratio of b less that of a.
        diff = arms[b][metric] - arms[a][metric]
        m = diff.shape[0]
        rows.append(
          {
            "cell": key,
            "arm_a": f"{a[0]}:{a[1]}",
            "arm_b": f"{b[0]}:{b[1]}",
            "metric": metric,
            "n_test": m,
            "diff_mean": float(diff.mean()),
            "diff_se": float(diff.std(ddof=1) / np.sqrt(m)),
          }
        )
  return pd.DataFrame(rows)


#: A replicate's mass is kept only if the effective sample size of its
#: importance ratios is at least this share of the test points: the rule of
#: the November mass study (E12), whose poor fits put mass where the truth
#: rarely samples, so that a few points carry most of the weight.
MIN_ESS_SHARE = 0.1


def _mass_row(log_ratio: np.ndarray) -> dict[str, float]:
  """Mass, its test-point error and ESS share from copula log ratios."""
  top = float(np.max(log_ratio))
  w = np.exp(log_ratio - top)
  m = w.shape[0]
  scale = math.exp(top) if math.isfinite(top) else math.nan
  return {
    "mass": float(w.mean() * scale),
    "mass_se": float(w.std(ddof=1) / math.sqrt(m) * scale),
    "ess_share": float(w.sum() ** 2 / (m * np.square(w).sum())),
  }


def pointwise_masses(collected: Collected) -> pd.DataFrame:
  """The total mass of every fitted copula, by importance sampling.

  The test points are draws from the truth, so their true transforms are
  draws from the true copula, and the mean of ``c_hat / c`` over them --
  the exponential of the stored copula log ratio, ``log c_hat - log c`` --
  estimates the integral of ``c_hat``. A vine member is not normalized for
  ``d >= 3``, and its divergence is understated by the log of its mass; a
  chain is, and its mass is a control at 1. The mixture's mass is the mean
  of its members'.

  Parameters
  ----------
  collected : Collected
      The cells, whose folders hold their ``pointwise`` tables.

  Returns
  -------
  pandas.DataFrame
      One row per cell, arm and member -- ``member`` a number, or
      ``"mixture"`` for the full mixture --: ``mass``, ``mass_se`` over the
      test points, ``ess_share``, ``(sum w)^2 / (m sum w^2)`` of the ratios
      ``w``, and ``estimable``, whether it reaches :data:`MIN_ESS_SHARE`.
  """
  rows: list[dict[str, object]] = []
  for key in collected.sources["cell"]:
    pointwise = read_table(
      collected.cell_dir(str(key)) / "pointwise", collected.fmt
    )
    if pointwise.empty:
      continue
    ordered = pointwise.sort_values(["member", "test_index"])
    for names, frame in ordered.groupby(
      ["decomposition", "copula_backend"], sort=True
    ):
      k = int(frame["member"].max()) + 1
      ratios = frame["copula_log_ratio"].to_numpy(dtype=float).reshape(k, -1)
      members: list[tuple[str, np.ndarray]] = [
        (str(j), ratios[j]) for j in range(k)
      ]
      members.append(("mixture", log_mean_exp(ratios)))
      for member, ratio in members:
        rows.append(
          {
            "cell": key,
            "decomposition": str(names[0]),
            "copula_backend": str(names[1]),
            "member": member,
            "k": k,
            **_mass_row(ratio),
          }
        )
  frame = pd.DataFrame(rows)
  if not frame.empty:
    frame["estimable"] = frame["ess_share"] >= MIN_ESS_SHARE
  return frame
