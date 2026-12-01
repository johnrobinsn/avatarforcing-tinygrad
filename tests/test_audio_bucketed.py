"""Bucketed (padded + masked) wav2vec2 features == exact-length features, for several lengths and buckets.

  python tests/test_audio_bucketed.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import avatarforcing_tinygrad  # noqa: F401,E402

import os  # noqa: E402

import numpy as np  # noqa: E402
from tinygrad import Device, Tensor  # noqa: E402

from avatarforcing_tinygrad.audio import load_audio_encoder  # noqa: E402
from avatarforcing_tinygrad.weights import load_flow  # noqa: E402
from avatarforcing_tinygrad.flow import FlowTransformer  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PRE = pathlib.Path(os.environ.get("AF_PRETRAINED", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir")))
FIX = np.load(pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "audio.npz")

if __name__ == "__main__":
  enc = load_audio_encoder(PRE / "wav2vec2-base-960h", load_flow(FlowTransformer(), PRE / "flow_transformer.pth"))
  speech = FIX["full_pcm"].astype(np.float32)
  failed = []
  for secs in (0.52, 1.0, 1.96, 2.36, 3.44):
    pcm = speech[:int(secs * 16000) // 640 * 640]
    for normalize in (False, True):
      from avatarforcing_tinygrad.audio import AudioEncoder
      p, n = AudioEncoder.prepare(pcm, normalize=normalize)
      exact = enc(Tensor(p).unsqueeze(0), n).numpy()[0]
      got = enc.bucketed(pcm, normalize=normalize)
      err = float(np.abs(got - exact).max() / max(1.0, np.abs(exact).max()))
      ok = got.shape == exact.shape and err < 1e-4
      if not ok: failed.append(f"{secs}/{normalize}")
      print(f"  [{Device.DEFAULT}] {'PASS' if ok else 'FAIL'} {secs:.2f} s ({n} frames), normalize={normalize}: max err {err:.2e}")
  print("FAILED: " + ", ".join(failed) if failed else "all passed")
  sys.exit(1 if failed else 0)
