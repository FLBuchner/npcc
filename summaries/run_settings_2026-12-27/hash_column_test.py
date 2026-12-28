"""How far a 1e-7 change of its inputs moves one regression, and why.

python hash_column_test.py SRC ROWS > hash_column_test.csv

Nori and TabPFN-3 append to the features a hash of each row (TabPFN after
rounding to 12 decimals), so a change in a last digit draws that column anew.
One regression per learner is fitted on the CPU on rows saved by a refit (tree 1, first pair, v given u and
x) and read at those rows, in sample and out of 5 folds: on the rows as saved,
and with every copula argument and covariate multiplied by 1 + 1e-7 U, U
uniform on (-1, 1), twice. All of it is done with the hash column and without:
TabPFN has a switch for it, Nori's step is made to add nothing. Only this
script does so; no result of the study was fitted without the column.

SRC is a checkout of the package at the commit named in COMMIT, whose study
settings are used; ROWS is the folder of the saved rows. Shifts are against
the same learner, reading and column on the rows as saved.
"""

import sys
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from synthefy_nori.inference.preprocess import FingerprintFeatureEncoder

from npcc.core.bicop import RosenblattBicop
from npcc.experiments.study.config import load_study
from npcc.experiments.study.runner import copula_controls, resolve_cells

CELLS = {
  "nori": (
    "iid__vine-b30df83c.e91cc737__d5__n500__nori__pf1__r1",
    "vgpu_vine_r1_new.npz",
  ),
  "tabpfn-quantiles": (
    "iid__vine-b30df83c.8e98e99c__d5__n500__tabpfn-quantiles__pf1__r0",
    "vgpu_tabpfn_vine_r0_new.npz",
  ),
}
EDGE = "t0e0_v_given_ux_"
CHANGE = 1e-7


def add_nothing(
  step: FingerprintFeatureEncoder,
  x: np.ndarray,
  is_test: bool = False,
  **kwargs: object,
) -> tuple[np.ndarray, list[int]]:
  """Nori's hash step without its column: the features as they came."""
  return x, step.categorical_features


def moved(values: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
  """Return the values, each changed by at most a relative 1e-7."""
  uniform = torch.rand(values.shape, generator=generator, dtype=values.dtype)
  return values * (1 + CHANGE * (2 * uniform - 1))


def main() -> None:
  source, folder = (Path(argument) for argument in sys.argv[1:3])
  config = load_study(source / "configs/study_s4_pit.toml")
  add_hash = FingerprintFeatureEncoder.transform
  rows = []
  for learner, (key, saved) in CELLS.items():
    replicate = int(key.rsplit("__r", 1)[1])
    cells = {c.key: c for c in resolve_cells(config, 317, reps=[replicate])}
    settings = copula_controls(config, cells[key], learner, torch.device("cpu"))
    with np.load(folder / saved) as table:
      x, y = (torch.as_tensor(table[EDGE + name]) for name in ("x", "y"))
    for folds in (1, 5):
      for column in (True, False):
        FingerprintFeatureEncoder.transform = (
          add_hash if column else add_nothing
        )
        controls = replace(settings, pit_folds=folds)
        if learner != "nori" and not column:
          off = {"inference_config": {"FINGERPRINT_FEATURE": False}}
          controls = replace(controls, backend_kwargs={"model_kwargs": off})
        first = None
        for change in range(3):
          generator = torch.Generator().manual_seed(change)
          x_c, y_c = (
            moved(values, generator) if change else values for values in (x, y)
          )
          # Nori prints a notice at every fit; stdout holds the table alone.
          with redirect_stdout(sys.stderr):
            margin = RosenblattBicop(controls).v_given_ux_.fit(y_c, x=x_c)
            h = margin.fitted_cdf().numpy()
            score = margin.fitted_logpdf().numpy()
          if first is None:
            first = h, score
          rows.append(
            {
              "learner": learner,
              "cell": key,
              "reading": "in sample" if folds == 1 else f"{folds} folds",
              "hash_column": column,
              "change": change,
              "rows": len(h),
              "h_median_abs": np.median(np.abs(h - first[0])),
              "h_max_abs": np.abs(h - first[0]).max(),
              "mean_log_density": score.mean(),
              "mean_shift": (score - first[1]).mean(),
            }
          )
          print(rows[-1], file=sys.stderr, flush=True)
  pd.DataFrame(rows).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
  main()
