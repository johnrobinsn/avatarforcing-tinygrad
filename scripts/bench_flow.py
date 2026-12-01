"""Flow transformer + sampler timing per block (the MLX port's bench.py metric).

  JITBEAM=2 python scripts/bench_flow.py [blocks=30]      # AF_DTYPE=float32|half|bfloat16 (default float32)

Steady block = condition + 8 denoising steps (CFG batch 2) + KV-update pass + cache shift, for 10 new frames.
"""
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import avatarforcing_tinygrad  # noqa: F401,E402

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor, dtypes  # noqa: E402

from avatarforcing_tinygrad.flow import BLOCK, CLIP, FlowTransformer  # noqa: E402
from avatarforcing_tinygrad.sampler import FastSampler  # noqa: E402
from avatarforcing_tinygrad.weights import load_flow, set_dtype  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PTH = os.environ.get("AF_FLOW_PTH", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir/flow_transformer.pth"))

if __name__ == "__main__":
  n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
  dt = {"float32": dtypes.float, "half": dtypes.half, "bfloat16": dtypes.bfloat16}[os.environ.get("AF_DTYPE", "float32")]
  m = FlowTransformer(); load_flow(m, PTH); set_dtype(m, dt)
  s, r = FastSampler(m), np.random.default_rng(0)
  rnd = lambda *shape: Tensor(r.standard_normal(shape).astype(np.float32)).realize()
  wa, wr = rnd(1, CLIP + BLOCK * (n + 2), 512), rnd(1, 512)
  sync = Device[Device.DEFAULT].synchronize
  prime = []
  for _ in range(3):  # primer: eager, capture, replay
    sync(); t0 = time.perf_counter(); x = s.prime(wa[:, :CLIP], wr, rnd(1, CLIP, 512)); sync(); prime.append((time.perf_counter() - t0) * 1000)
  if os.environ.get("GCFREEZE"): import gc; gc.collect(); gc.freeze(); gc.disable()
  steps = []
  for b in range(n):
    t = CLIP + b * BLOCK
    w = wa[:, t - 2:t + BLOCK]; noise = rnd(1, BLOCK, 512)
    sync(); t0 = time.perf_counter(); x = s.step(w, wr, x, noise, t - 2); sync(); steps.append((time.perf_counter() - t0) * 1000)
  if os.environ.get("SHOW"): print("per-block ms:", " ".join(f"{t:.0f}" for t in steps))
  warm = np.array(steps[3:])
  print(f"{Device.DEFAULT} {dt.name}: primer {prime[-1]:.1f} ms (first calls {prime[0]:.0f}/{prime[1]:.0f} ms); "
        f"steady block median {np.median(warm):.1f} ms, min {warm.min():.1f}, max {warm.max():.1f} (first calls {steps[0]:.0f}/{steps[1]:.0f} ms)")
