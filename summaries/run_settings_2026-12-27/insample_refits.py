"""In-sample cells of S4 refitted on other cards, CPU counts and commits.

python insample_refits.py STORED REFITS > insample_refits.csv

STORED is S4's in-sample run (s4-pit) and REFITS the folder of the refits, both
named in COMMIT and only read. One row per refit. ``joint`` and ``copula`` are
the mean shifts, refit less stored, of the two log scores over the first
``points`` test points of the cell, which has 8,192; ``largest`` is the largest
change of one point in the joint score. ``copula`` is empty where a refit
evaluated the joint score alone. Where only the margins were refitted, ``joint``
is the shift of the summed margin log densities. ``inputs`` says whether the
refit read the stored cell's inputs as they are or with every training
transform multiplied by 1 + 1e-7 U, U uniform on (-1, 1).
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

R0 = "iid__vine-b30df83c.8e98e99c__d5__n500__{}__pf1__r0"
R1 = "iid__vine-b30df83c.e91cc737__d5__n500__{}__pf1__r1"
VGPU, CPU, RTX = "GRID A100D-20C", "none", "NVIDIA GeForce RTX 3090"
CHAIN, OLD, NEW = "24982f4", "a763113", "5499f38"
SAME, MOVED = "as stored", "moved 1e-7"


class Refit(NamedTuple):
  """One refit: what was fitted, with what, and the file that holds it."""

  cell: str
  estimator: str
  part: str
  commit: str
  card: str
  cpus: str
  table: str
  inputs: str = SAME
  copula: bool = True


def scratch(cell: str, card: str, cpus: str, folder: str) -> Refit:
  """A chain refitted from scratch by npcc-study, margins and copula."""
  table = f"{folder}/cells/{cell}/pointwise.parquet"
  return Refit(cell, "chain", "both", NEW, card, cpus, table)


def ten_vines(stored: Path) -> list[Refit]:
  """The ten vines at d = 5, n = 500, as stored and with inputs moved."""
  pattern = "iid__vine-*__d5__n500__nori__pf1__r*"
  cells = [folder.name for folder in (stored / "cells").glob(pattern)]
  return [
    Refit(
      cell,
      "vine",
      "copula",
      NEW,
      RTX,
      "2",
      f"out/many_vine_d5n500_15449077.npz:{cell.rsplit('__', 1)[1]}_{move}",
      inputs,
      False,
    )
    for cell in sorted(cells, key=lambda name: int(name.rsplit("__r", 1)[1]))
    for move, inputs in enumerate((SAME, MOVED))
  ]


def refits(stored: Path) -> list[Refit]:
  """Every refit, chains first."""
  wide = "iid__vine-b30df83c.cb348f56__d10__n{}__nori__pf1__r0"
  long = "iid__vine-b30df83c.8e98e99c__d5__n2000__nori__pf1__r0"
  r0, r1 = R0.format("nori"), R1.format("nori")
  return [
    scratch(wide.format(2000), VGPU, "4 threads", "scratch-chain-vgpu"),
    scratch(wide.format(500), RTX, "4", "scratch-chain-3090-15448686"),
    scratch(long, RTX, "4", "scratch-chain-3090-15448686"),
    Refit(
      r1,
      "chain",
      "margins",
      NEW,
      VGPU,
      "4 threads",
      "out/vgpu_margins_r1_new.npz",
    ),
    Refit(
      r1, "chain", "copula", NEW, VGPU, "4 threads", "out/vgpu_chain_r1_new.npz"
    ),
    Refit(
      r1,
      "chain",
      "copula",
      CHAIN,
      VGPU,
      "4 threads",
      "out/vgpu_chain_r1_24982.npz",
    ),
    Refit(r1, "chain", "copula", NEW, CPU, "2 threads", "out/chain_r1_new.npz"),
    Refit(
      r1, "chain", "copula", CHAIN, CPU, "2 threads", "out/chain_r1_24982.npz"
    ),
    Refit(
      r0, "chain", "copula", NEW, VGPU, "4 threads", "out/vgpu_chain_r0_new.npz"
    ),
    Refit(
      r1, "vine", "copula", NEW, RTX, "2", "out/g3090b_vine_r1_new_2cpu.npz"
    ),
    Refit(
      r1, "vine", "copula", NEW, RTX, "4", "out/g3090b_vine_r1_new_4cpu.npz"
    ),
    Refit(
      r1,
      "vine",
      "copula",
      OLD,
      RTX,
      "4",
      "out/g3090b_vine_r1_old_4cpu_m1024.npz",
      copula=False,
    ),
    *(
      Refit(
        r1,
        "vine",
        "copula",
        NEW,
        RTX,
        "4",
        f"out/g3090b_vine_r1_new_p1e-7_s{seed}.npz",
        MOVED,
        False,
      )
      for seed in (1, 2, 3)
    ),
    Refit(
      r1,
      "vine",
      "copula",
      NEW,
      VGPU,
      "4 threads",
      f"noricheck-20261228/b1/cells/{r1}/pointwise.parquet",
    ),
    Refit(
      r1,
      "vine",
      "copula",
      NEW,
      VGPU,
      "2",
      "out/vgpu_vine_r1_new_2cpu.npz",
      copula=False,
    ),
    Refit(
      r1,
      "vine",
      "copula",
      OLD,
      VGPU,
      "4 threads",
      "out/vgpu_vine_r1_old.npz",
      copula=False,
    ),
    Refit(
      r1,
      "vine",
      "copula",
      NEW,
      VGPU,
      "16 threads",
      "out/vgpu_vine_r1_new_p1e-7_s1.npz",
      MOVED,
      False,
    ),
    Refit(
      r0,
      "vine",
      "copula",
      NEW,
      VGPU,
      "4 threads",
      f"noricheck-20261228/alone/cells/{r0}/pointwise.parquet",
    ),
    Refit(
      r0,
      "vine",
      "copula",
      OLD,
      VGPU,
      "4 threads",
      "out/vgpu_vine_r0_old.npz",
      copula=False,
    ),
    Refit(r0, "vine", "copula", OLD, CPU, "2 threads", "out/vine_r0_old_a.npz"),
    *ten_vines(stored),
    Refit(
      R0.format("tabpfn-quantiles"),
      "vine",
      "copula",
      NEW,
      VGPU,
      "4 threads",
      "out/vgpu_tabpfn_vine_r0_new.npz",
      copula=False,
    ),
    Refit(
      R0.format("tabicl"),
      "vine",
      "copula",
      NEW,
      VGPU,
      "4 threads",
      "out/vgpu_tabicl_vine_r0_new.npz",
      copula=False,
    ),
    Refit(
      R0.format("tabicl"),
      "vine",
      "copula",
      NEW,
      CPU,
      "2 threads",
      "out/tabicl_vine_r0_new.npz",
    ),
  ]


def stored_cpus(cell: str, estimator: str) -> int:
  """CPUs Slurm gave the job that stored this estimator (sacct)."""
  if estimator == "chain":
    return 8
  return 8 if "__tabicl__" in cell else 2


def scores(
  path: Path, estimator: str, labels: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
  """The joint and the copula log scores of one pointwise table."""
  table = pd.read_parquet(path)
  label = next(
    name for name in labels if (table["decomposition"] == name).any()
  )
  table = table[table["decomposition"] == label].sort_values("test_index")
  if estimator and list(table["test_index"]) != list(range(len(table))):
    raise ValueError(f"{path} must hold every test point once")
  return table["log_ratio"].to_numpy(), table["copula_log_ratio"].to_numpy()


def main() -> None:
  stored, folder = (Path(argument) for argument in sys.argv[1:3])
  rows = []
  for refit in refits(stored):
    cell = stored / "cells" / refit.cell
    joint, copula = scores(
      cell / "pointwise.parquet", refit.estimator, (refit.estimator,)
    )
    name, _, entry = refit.table.partition(":")
    if name.endswith(".parquet"):
      new_joint, new_copula = scores(
        folder / name,
        refit.estimator,
        (f"{refit.estimator}-refit", refit.estimator),
      )
    else:
      with np.load(folder / name) as table:
        if refit.part == "margins":
          new_joint = table["margin_logs"].sum(axis=1)
          with np.load(cell / "copula_data.npz") as data:
            joint = data["margin_logs"].sum(axis=1)
          new_copula = None
        else:
          new_joint = table[entry or f"joint_{refit.estimator}"]
          new_copula = (
            table[f"copula_{refit.estimator}"] if refit.copula else None
          )
    points = len(new_joint)
    moved = new_joint - joint[:points]
    arms = pd.read_parquet(cell / "arms.parquet").set_index("decomposition")
    rows.append(
      {
        "cell": refit.cell,
        "estimator": refit.estimator,
        "refitted": refit.part,
        "inputs": refit.inputs,
        "stored_commit": str(arms.loc[refit.estimator, "commit"])[:7],
        "stored_card": arms.loc[refit.estimator, "device_name"],
        "stored_cpus": stored_cpus(refit.cell, refit.estimator),
        "refit_commit": refit.commit,
        "refit_card": refit.card,
        "refit_cpus": refit.cpus,
        "points": points,
        "identical": int((moved == 0).sum()),
        "joint": moved.mean(),
        "copula": (
          None if new_copula is None else (new_copula - copula[:points]).mean()
        ),
        "largest": np.abs(moved).max(),
      }
    )
  pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
  main()
