"""Motion decoder timing: 10 frames (one block) at 512x512. AF_DTYPE=float32|half; JITBEAM=2 recommended.

  python scripts/bench_decoder.py [runs=15]
"""
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import avatarforcing_tinygrad  # noqa: F401,E402

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor, TinyJit, dtypes  # noqa: E402

from avatarforcing_tinygrad.motion import decoder_to_dtype, feats_to_nhwc, load_motion  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PTH = os.environ.get("AF_MOTION_PTH", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir/motion_autoencoder.pth"))

if __name__ == "__main__":
  runs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
  dt = {"float32": dtypes.float, "half": dtypes.half}[os.environ.get("AF_DTYPE", "half")]
  F = np.load(pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "motion.npz")
  enc, dec = load_motion(PTH)
  s_r, feats = enc(Tensor(F["image"]))
  if dt != dtypes.float: decoder_to_dtype(dec, dt)
  fn = feats_to_nhwc(feats, 10, dt if dt != dtypes.float else None)
  jit = TinyJit(lambda s: dec(s, fn).realize())
  r, sync, times = np.random.default_rng(0), Device[Device.DEFAULT].synchronize, []
  for i in range(runs):
    s = (s_r.unsqueeze(1) + Tensor(r.standard_normal((1, 10, 512)).astype(np.float32) * 0.3)).reshape(10, 512).realize()
    sync(); t0 = time.perf_counter(); jit(s); sync(); times.append((time.perf_counter() - t0) * 1000)
  warm = np.array(times[3:])
  print(f"{Device.DEFAULT} decoder {dt.name}, 10 frames 512x512: median {np.median(warm):.1f} ms, min {warm.min():.1f} "
        f"(first calls {times[0]:.0f}/{times[1]:.0f} ms)")
