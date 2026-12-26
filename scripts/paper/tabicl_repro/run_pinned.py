"""npcc-study with TabICL's free-memory queries pinned, every pass logged.

TabICL sizes each pass's batches and picks its offload mode from the GPU and
CPU memory free at that moment. Both are pinned here to constants, so two runs
batch identically whatever else holds the card; each pass's batch size and
offload mode are appended to WS_PASS_LOG. Given 'private', TabICL's own
regressor replaces the sharing one.
"""

import os
import sys

import torch
from tabicl._model import inference

GPU_FREE_MB = 4096.0
CPU_FREE_MB = 8192.0
log = open(os.environ["WS_PASS_LOG"], "w")

if os.environ.get("WS_MEM_FRACTION"):
  torch.cuda.set_per_process_memory_fraction(
    float(os.environ["WS_MEM_FRACTION"])
  )

Manager = inference.InferenceManager
Manager.get_available_gpu_memory = lambda self: GPU_FREE_MB
Manager.get_available_cpu_memory = lambda self: CPU_FREE_MB
estimate = Manager.estimate_safe_batch_size
resolve = Manager._resolve_offload_mode


def logged_estimate(self, seq_len, *args, **kwargs):
  mem, bs = estimate(self, seq_len, *args, **kwargs)
  log.write(f"{self.enc_name} seq_len={seq_len} free={mem:.0f} batch={bs}\n")
  return mem, bs


def logged_resolve(self, output_mb, *args, **kwargs):
  mode, reason = resolve(self, output_mb, *args, **kwargs)
  log.write(
    f"{self.enc_name} output_mb={output_mb:.3f} mode={mode} reason={reason}\n"
  )
  return mode, reason


split = Manager.compute_split_sizes


def logged_split(batch_dims, batch_size):
  # Called once per attempt, so an OOM retry at a halved batch shows here.
  log.write(f"split batch_dims={tuple(batch_dims)} batch={batch_size}\n")
  return split(batch_dims, batch_size)


Manager.compute_split_sizes = staticmethod(logged_split)
Manager.estimate_safe_batch_size = logged_estimate
Manager._resolve_offload_mode = logged_resolve

if sys.argv[1] == "private":
  import tabicl

  import npcc.core.backends.tabicl as adapter

  adapter.SharedTabICLRegressor = tabicl.TabICLRegressor

from npcc.experiments.study.cli import main

code = main(sys.argv[2:])
log.close()
print(
  f"{sys.argv[1]}: max_memory_allocated since last reset "
  f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
)
sys.exit(code)
