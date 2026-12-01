"""tinygrad flow transformer + sampler vs the PyTorch reference (fixtures/flow.npz from scripts/make_fixtures.py).

  python tests/test_flow_parity.py [path/to/flow_transformer.pth]
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import avatarforcing_tinygrad  # noqa: F401,E402  (before tinygrad)

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor  # noqa: E402

from avatarforcing_tinygrad.flow import BLOCK, CLIP, FlowTransformer, cross_mask_primer, cross_mask_steady, rope_table, self_mask  # noqa: E402
from avatarforcing_tinygrad.sampler import FastSampler, Sampler  # noqa: E402
from avatarforcing_tinygrad.weights import load_flow  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PTH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AF_FLOW_PTH", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir/flow_transformer.pth"))
FAILED = 0


def check(name, got, ref, tol):
  global FAILED
  got, ref = np.asarray(got, np.float32), np.asarray(ref, np.float32)
  err = float(np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
  ok = got.shape == ref.shape and err <= tol
  FAILED += not ok
  print(f"[{Device.DEFAULT}] {'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e}) shape {got.shape}")


def main():
  F = np.load(ROOT / "fixtures" / "flow.npz")
  m = FlowTransformer(); load_flow(m, PTH)
  T = lambda a: Tensor(np.asarray(a, np.float32))
  B, start, ts = 2, int(F["fw_start"]), F["fw_ts"].tolist()

  # condition (fixture used compute_condition directly, not the CFG concat)
  z50 = Tensor.zeros(B, CLIP, 512)
  c50 = m.c_embedder(z50, z50, T(F["fw_wa50"]))
  check("condition c (B=2, 50 frames)", c50.numpy(), F["fw_c50"], 1e-4)

  # primer forward
  ada, final = m.adaLN(Tensor.full((B, CLIP), ts[2]))
  cos, sin = (T(a) for a in rope_table(0, CLIP))
  v, _ = m(T(F["fw_x50"]), c50, T(F["fw_wr"]), ada, final, Tensor(self_mask()), Tensor(cross_mask_primer()), cos, sin)
  check("primer forward N=50", v.numpy(), F["fw_primer"], 1e-3)

  # steady forward with cache read + update
  z12 = Tensor.zeros(B, BLOCK + 2, 512)
  c12 = m.c_embedder(z12, z12, T(F["fw_wa12"]))
  ada, final = m.adaLN(T(np.array([[0.0] * 2 + [ts[5]] * BLOCK] * B)))
  cos, sin = (T(a) for a in rope_table(start, BLOCK + 2))
  caches = []
  for i in range(8):
    kv0, kvx = F[f"fw_kv0_{i}"][0], F[f"fw_kv0x_{i}"][0]
    caches.append(((T(kv0[:B]), T(kv0[B:])), (T(kvx[:B]), T(kvx[B:]))))
  v, new = m(T(F["fw_x12"]), c12, T(F["fw_wr"]), ada, final, Tensor(self_mask()[-12:]), Tensor(cross_mask_steady()), cos, sin, caches)
  check("steady forward N=12 + KV cache", v.numpy(), F["fw_steady"], 1e-3)
  for i in (0, 7):
    (sk, sv), _ = caches[i]
    (k, _), (ck, cv) = new[i]
    check(f"block {i} self-cache k after update", sk[:, :, BLOCK:].cat(k[:, :, :-2], dim=2).numpy(), F[f"fw_kv1_self_k_{i}"], 1e-3)
    check(f"block {i} cross-cache v after update", cv[:, :, -4:-2].numpy(), F[f"fw_kv1_cross_v_{i}"], 1e-3)

  # full streaming loop: primer + n steady blocks (errors compound through 8 denoising steps per block)
  s, n = (FastSampler(m) if os.environ.get("FAST", "1") == "1" else Sampler(m)), int(F["loop_n"])
  print(f"sampler: {type(s).__name__}")
  x = s.prime(T(F["loop_wa"][:, :CLIP]), T(F["loop_wr"]), T(F["loop_noise_0"]))
  check("loop primer latents (50)", x.numpy(), F["loop_latent_0"], 2e-3)
  for b in range(n):
    t = CLIP + b * BLOCK
    x = s.step(T(F["loop_wa"][:, t - 2:t + BLOCK]), T(F["loop_wr"]), x, T(F[f"loop_noise_{b + 1}"]), t - 2)
    check(f"loop block {b + 1} latents (12)", x.numpy(), F[f"loop_latent_{b + 1}"], 5e-3)
  return FAILED


if __name__ == "__main__":
  sys.exit(1 if main() else 0)
