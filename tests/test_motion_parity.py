"""tinygrad motion autoencoder vs PyTorch (fixtures/motion.npz from scripts/make_motion_fixtures.py)."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import avatarforcing_tinygrad  # noqa: F401,E402

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor  # noqa: E402

from avatarforcing_tinygrad.motion import feats_to_nhwc, load_motion  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PTH = os.environ.get("AF_MOTION_PTH", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir/motion_autoencoder.pth"))
FAILED = 0


def check(name, got, ref, tol):
  global FAILED
  err = float(np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
  ok = got.shape == ref.shape and err <= tol
  FAILED += not ok
  print(f"[{Device.DEFAULT}] {'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e}) shape {got.shape}")


if __name__ == "__main__":
  F = np.load(ROOT / "fixtures" / "motion.npz")
  enc, dec = load_motion(PTH)
  s_r, feats = enc(Tensor(F["image"]))
  check("encoder s_r", s_r.numpy(), F["s_r"], 1e-4)
  check("identity r_s = direction(fc(s_r))", dec.direction(enc.fc(s_r)).numpy(), F["r_s"], 1e-4)
  for f in feats:
    n = f.shape[-1]
    if f"feat_{n}" in F.files: check(f"encoder feature {n}x{n}", f.numpy(), F[f"feat_{n}"], 1e-4)
    else:
      a = f.numpy(); st = np.array([a.mean(), a.std(), np.abs(a).max()])
      check(f"encoder feature {n}x{n} (mean/std/max)", st, F[f"featstat_{n}"], 1e-3)
  s = (s_r.unsqueeze(1) + Tensor(F["latents"])).reshape(2, -1)
  frames = dec(s, feats_to_nhwc(feats, 2)).numpy()
  check("decoded frames (2 x 3 x 512 x 512)", frames, F["frames"], 1e-3)
  sys.exit(1 if FAILED else 0)
