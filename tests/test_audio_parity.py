"""tinygrad wav2vec2 + audio projection vs PyTorch (fixtures/audio.npz from scripts/make_audio_fixtures.py)."""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import avatarforcing_tinygrad  # noqa: F401,E402

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor  # noqa: E402

from avatarforcing_tinygrad.audio import AudioEncoder, load_audio_encoder  # noqa: E402
from avatarforcing_tinygrad.flow import FlowTransformer  # noqa: E402
from avatarforcing_tinygrad.weights import load_flow  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
AF = os.environ.get("AF_PRETRAINED", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir"))
FAILED = 0


def check(name, got, ref, tol):
  global FAILED
  err = float(np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
  ok = got.shape == ref.shape and err <= tol
  FAILED += not ok
  print(f"[{Device.DEFAULT}] {'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e}) shape {got.shape}")


if __name__ == "__main__":
  F = np.load(ROOT / "fixtures" / "audio.npz")
  rest = load_flow(FlowTransformer(), f"{AF}/flow_transformer.pth")
  enc = load_audio_encoder(f"{AF}/wav2vec2-base-960h", rest)
  for name in ("full", "short"):
    pcm, n = AudioEncoder.prepare(F[f"{name}_pcm"], int(F[f"{name}_n"]), normalize=False)  # fixture PCM is normalised already
    hs = enc.wav2vec2(Tensor(pcm).unsqueeze(0), n)
    check(f"{name}: wav2vec2 layer 1", hs[0].numpy(), F[f"{name}_h1"], 1e-4)
    check(f"{name}: wav2vec2 layer 12", hs[11].numpy(), F[f"{name}_h12"], 1e-3)
    check(f"{name}: projected audio features wa", enc(Tensor(pcm).unsqueeze(0), n).numpy(), F[f"{name}_wa"], 1e-3)
  sys.exit(1 if FAILED else 0)
