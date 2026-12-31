"""Synthetic runs of S1 to S4-d holding both vine densities, for the summary.

Each cell holds the chain, the 10-fold vine and the three arms of its
rebuild (``-refit``, ``-onedir``, ``-orders``), the independence copula
and the constant copulas, with log ratios drawn from one seeded generator,
so the runs, and the summaries read from them, are the same on every
machine. :data:`COMMANDS` gives each study's ``npcc-summary`` arguments as
the paper's commands read them today: the one-direction vine and the refit
asked for, the order mixture held by the cells but not asked for.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tests.experiments._study_cells import Ratios, write_cell

TABPFN = "tabpfn-quantiles"
NORI = "nori"
TRAINING = "vine-folds10"
ONEDIR = f"{TRAINING}-onedir"
ORDERS = f"{TRAINING}-orders"
REFIT = f"{TRAINING}-refit"
CONSTANTS: tuple[str, ...] = ("vine", "gaussian", "tll-vine")
M = 16


def _ratios(
  rng: np.random.Generator, value: float, k: int = 1, sd: float = 0.05
) -> np.ndarray:
  """Log ratios whose divergence is near ``value``, ``k`` members."""
  return -(value + sd * rng.standard_normal((k, M)))


def _pair(
  rng: np.random.Generator, joint: float, copula: float, k: int = 1
) -> Ratios:
  return _ratios(rng, joint, k), _ratios(rng, copula, k)


def iid_arms(
  rng: np.random.Generator,
  backend: str,
  shift: float,
  *,
  vine: str = TRAINING,
  densities: bool = True,
  constants: bool = True,
) -> dict[tuple[str, str], Ratios]:
  """One i.i.d. cell's arms, every divergence moved by ``shift``."""
  arms = {
    ("chain", backend): _pair(rng, 0.30 + shift, 0.10 + shift, k=5),
    (vine, backend): _pair(rng, 0.22 + shift, 0.06 + shift, k=5),
    ("independence", "none"): _pair(rng, 0.60 + shift, 0.40),
  }
  if densities:
    arms[(f"{vine}-refit", backend)] = _pair(rng, 0.21 + shift, 0.05, k=5)
    arms[(f"{vine}-onedir", backend)] = _pair(rng, 0.25 + shift, 0.08)
    arms[(f"{vine}-orders", backend)] = _pair(rng, 0.23 + shift, 0.07)
  if constants:
    for i, family in enumerate(CONSTANTS):
      arms[("constant", family)] = _pair(
        rng, 0.35 + 0.02 * i + shift, 0.15 + 0.02 * i
      )
  return arms


def write_rebuild_checks(root: Path, key: str, check: str = "pass") -> None:
  """The cell's ``arms`` table: every arm done, each rebuilt one checked."""
  folder = root / "cells" / key
  cell = pd.read_parquet(folder / "cells.parquet").iloc[0].to_dict()
  scores = pd.read_parquet(folder / "scores.parquet")
  arms = scores[["decomposition", "copula_backend"]].drop_duplicates()
  rebuilt = arms["decomposition"].str.endswith(("-refit", "-onedir", "-orders"))
  axes = [c for c in cell if c not in ("kind", "n_test")]
  arms = arms.assign(
    **{k: cell[k] for k in axes},
    status="done",
    rebuild_check=rebuilt.map({True: check, False: None}),
  )
  arms.to_parquet(folder / "arms.parquet", index=False)


def write_s1(root: Path, *, d: tuple[int, ...] = (3, 5), seed: int = 1) -> None:
  """S1: two DGPs, ``d``, two ``n``, two backends, three replicates."""
  rng = np.random.default_rng(seed)
  for dgp in ("vine", "mixture"):
    for dim in d:
      for n in (500, 1000):
        for backend in (TABPFN, NORI):
          for rep in range(3):
            shift = 0.01 * rep + 0.02 * (backend == NORI) + 0.005 * dim
            key = write_cell(
              root,
              iid_arms(rng, backend, shift),
              dgp=dgp,
              d=dim,
              n=n,
              backend=backend,
              rep=rep,
            )
            write_rebuild_checks(root, key)


def write_s2(root: Path, seed: int = 2) -> None:
  """S2: S1's processes at one covariate value, d = 5, two ``n``."""
  rng = np.random.default_rng(seed)
  for dgp in ("vine", "mixture"):
    for n in (500, 1000):
      for backend in (TABPFN, NORI):
        for rep in range(3):
          shift = 0.01 * rep + 0.02 * (backend == NORI)
          key = write_cell(
            root,
            iid_arms(rng, backend, shift),
            setting="unconditional",
            dgp=dgp,
            d=5,
            n=n,
            backend=backend,
            rep=rep,
          )
          write_rebuild_checks(root, key)


def write_s3(root: Path, seed: int = 3) -> None:
  """S3: d = 3, two lengths, two backends, replicates 0-3."""
  rng = np.random.default_rng(seed)
  for backend in ("timesfm", TABPFN):
    for length in (365, 730):
      for rep in range(4):
        shift = 0.01 * rep + 0.02 * (backend == TABPFN) + 0.001 * length / 365
        arms = iid_arms(rng, backend, shift, vine="vine", constants=False)
        arms[("recal", "none")] = _pair(rng, 0.50 + shift, 0.35)
        for family in ("vine", "gaussian", "recal-vine"):
          arms[("constant", family)] = _pair(rng, 0.40 + shift, 0.2)
        key = write_cell(
          root,
          arms,
          setting="forecasting",
          dgp="seasonal",
          d=3,
          n=1460,
          backend=backend,
          pit_folds=5,
          context_length=length,
          native_levels="native",
          rep=rep,
        )
        write_rebuild_checks(root, key)


def write_s4d(s1: Path, s4d: Path, seed: int = 4) -> None:
  """S1's vine cells and S4-d's at d = 5, n = 1000, replicates 0-2."""
  rng = np.random.default_rng(seed)
  for rep in range(3):
    for root, dgp in ((s1, "vine"), (s4d, "cvine")):
      key = write_cell(
        root,
        iid_arms(rng, TABPFN, 0.01 * rep),
        dgp=dgp,
        d=5,
        n=1000,
        rep=rep,
      )
      write_rebuild_checks(root, key)


def write_s4(roots: dict[str, Path], seed: int = 5) -> None:
  """S1 and S4's parts at d = 3, n = 500, two backends, replicates 0-2."""
  rng = np.random.default_rng(seed)
  for backend in (TABPFN, NORI):
    for rep in range(3):
      shift = 0.01 * rep + 0.02 * (backend == NORI)
      key = write_cell(
        roots["s1"],
        iid_arms(rng, backend, shift, constants=False),
        d=3,
        n=500,
        backend=backend,
        rep=rep,
      )
      write_rebuild_checks(roots["s1"], key)
      k10 = iid_arms(rng, backend, shift, constants=False)
      k10[(TRAINING, backend)] = _pair(rng, 0.22 + shift, 0.06, k=10)
      key = write_cell(roots["k"], k10, d=3, n=500, backend=backend, rep=rep)
      write_rebuild_checks(roots["k"], key)
      svine = {
        ("svine-folds10", backend): _pair(rng, 0.24 + shift, 0.07, k=5),
        ("svine-folds10-onedir", backend): _pair(rng, 0.26 + shift, 0.09),
        ("svine-folds10-orders", backend): _pair(rng, 0.25 + shift, 0.08),
      }
      key = write_cell(
        roots["svine"], svine, d=3, n=500, backend=backend, rep=rep
      )
      write_rebuild_checks(roots["svine"], key)
      for part, folds in (("pit", 1), ("pit5", 5)):
        arms = {
          ("chain", backend): _pair(rng, 0.35 + shift, 0.12),
          ("vine", backend): _pair(rng, 0.27 + shift, 0.08),
          ("independence", "none"): _pair(rng, 0.60 + shift, 0.40),
        }
        write_cell(
          roots[part],
          arms,
          pit_folds=folds,
          d=3,
          n=500,
          backend=backend,
          rep=rep,
        )


def write_runs(root: Path) -> dict[str, list[str]]:
  """Every study's runs under ``root``, and each command's arguments.

  Returns
  -------
  dict of str to list of str
      Each study's ``npcc-summary`` arguments but ``--out``.
  """
  s1 = root / "s1"
  write_s1(s1)
  write_s2(root / "s2")
  write_s3(root / "s3")
  write_s4d(root / "s4d-s1", root / "s4d")
  parts = {p: root / f"s4-{p}" for p in ("s1", "k", "svine", "pit", "pit5")}
  write_s4(parts)
  asked = ["--arm", ONEDIR, "--arm", REFIT]
  return {
    "s1": [
      "s1",
      "--in",
      str(s1),
      "--adopt",
      TRAINING,
      *asked,
      "--arm",
      "constant",
      "--include-incomplete-d",
    ],
    "s2": [
      "s2",
      "--in",
      str(root / "s2"),
      "--adopt",
      TRAINING,
      *asked,
      "--arm",
      "constant",
    ],
    "s3": [
      "s3",
      "--in",
      str(root / "s3"),
      "--arm",
      "vine-onedir",
      "--arm",
      "constant",
      "--reps",
      "1-3",
    ],
    "s4d": [
      "s4d",
      "--in",
      f"s1={root / 's4d-s1'}",
      "--in",
      f"s4d={root / 's4d'}",
      "--adopt",
      TRAINING,
      "--arm",
      ONEDIR,
      "--arm",
      "constant",
    ],
    "s4": [
      "s4",
      *(a for p, path in parts.items() for a in ("--in", f"{p}={path}")),
      "--adopt",
      f"s1:{TRAINING}",
      "--adopt",
      f"k:{TRAINING}",
      "--adopt",
      "svine:svine-folds10",
    ],
  }
