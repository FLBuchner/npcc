"""GPU memory held per fitted TabICL regressor, with and without sharing."""

import gc
import sys

import numpy as np
import torch
from tabicl import TabICLRegressor

from npcc.core.backends.tabicl import SharedTabICLRegressor

cls = {"shared": SharedTabICLRegressor, "private": TabICLRegressor}[sys.argv[1]]
rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 9))
y = x.sum(axis=1) + rng.normal(size=1000)
held = {}
for count in (2, 20):
  gc.collect()
  torch.cuda.empty_cache()
  base = torch.cuda.memory_allocated()
  regressors = [
    cls(n_estimators=1, device="cuda").fit(x, y) for _ in range(count)
  ]
  held[count] = (torch.cuda.memory_allocated() - base) / 2**20
  print(f"{sys.argv[1]}: {count} regressors hold {held[count]:.1f} MiB")
  del regressors
print(f"{sys.argv[1]}: per regressor {(held[20] - held[2]) / 18:.2f} MiB")
