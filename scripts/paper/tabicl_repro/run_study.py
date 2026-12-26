"""npcc-study, with TabICL's network shared or, given 'private', not."""

import os
import sys

import torch

# Cap this process, so the S1 loop sharing the card is never the one to OOM.
if os.environ.get("WS_MEM_FRACTION"):
  torch.cuda.set_per_process_memory_fraction(
    float(os.environ["WS_MEM_FRACTION"])
  )

if sys.argv[1] == "private":
  import tabicl

  import npcc.core.backends.tabicl as adapter

  adapter.SharedTabICLRegressor = tabicl.TabICLRegressor

from npcc.experiments.study.cli import main

code = main(sys.argv[2:])
print(
  f"{sys.argv[1]}: max_memory_allocated since last reset "
  f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved "
  f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB"
)
sys.exit(code)
