"""Run the full tinygrad pipeline on the end-to-end reference's inputs and compare frames (per-frame SSIM).

  JITBEAM=2 python scripts/run_stream.py [--mp4 out.mp4]     # AF_FLOW_DTYPE / AF_DECODER_DTYPE = float32|half

Uses data/e2e_reference.npz (scripts/make_e2e_reference.py): the same noise, the same speech (re-encoded here by the
tinygrad wav2vec2) and the same portrait. Reports per-block timing (steady state) and SSIM vs the fp32 PyTorch frames.
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import avatarforcing_tinygrad  # noqa: F401,E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tinygrad import Device, dtypes  # noqa: E402

from avatarforcing_tinygrad.pipeline import AvatarPipeline  # noqa: E402

SIBLINGS = pathlib.Path(__file__).resolve().parents[2]  # the folder holding this repo, AvatarVoice and the other ports
PRE = os.environ.get("AF_PRETRAINED", str(SIBLINGS / "AvatarVoice/avatarforcing/pretrained_dir"))
PORTRAIT = os.environ.get("AF_PORTRAIT", str(SIBLINGS / "AvatarVoice/data/rumi.jpg"))
SPEECH = os.environ.get("AF_SPEECH", str(SIBLINGS / "parakeet-tinygrad/samples/hello.wav"))
DT = {"float32": dtypes.float, "half": dtypes.half, "bfloat16": dtypes.bfloat16}


def load_wav(path):
  import wave
  with wave.open(str(path)) as w: return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


if __name__ == "__main__":
  from skimage.metrics import structural_similarity
  R = np.load(ROOT / "data" / "e2e_reference.npz")
  fd, dd = DT[os.environ.get("AF_FLOW_DTYPE", "half")], DT[os.environ.get("AF_DECODER_DTYPE", "half")]
  pipe = AvatarPipeline(PRE, flow_dtype=fd, decoder_dtype=dd)
  pipe.set_reference(np.array(Image.open(PORTRAIT).convert("RGB").resize((512, 512), Image.BICUBIC)))
  wa = pipe.audio_features(load_wav(SPEECH))[:, :R["wa"].shape[1]]
  noises = [R[f"noise_{i}"] for i in range(len([k for k in R.files if k.startswith("noise_")]))]
  frames, timings = [], []
  for f, t in pipe.stream(wa, noises):
    frames.append(f); timings.append(t)
  frames = np.concatenate(frames)
  ref = R["frames"]
  ssim = np.array([structural_similarity(a, b, channel_axis=2, data_range=255) for a, b in zip(frames, ref)])
  steady = [t for t in timings[5:]][2:]  # skip the first steady blocks (JIT capture)
  tot = np.array([t.total_ms for t in steady]); flow = np.array([t.flow_ms for t in steady]); dec = np.array([t.decode_ms for t in steady])
  print(f"{Device.DEFAULT} flow {fd.name} / decoder {dd.name}: {len(frames)} frames; steady block (10 frames) "
        f"flow {np.median(flow):.1f} + decode {np.median(dec):.1f} = {np.median(tot):.1f} ms median (max {tot.max():.1f}); "
        f"realtime factor {np.median(tot) / 400:.2f}")
  print(f"SSIM vs fp32 PyTorch: mean {ssim.mean():.4f}, min {ssim.min():.4f}, frames >= 0.995: {(ssim >= 0.995).mean():.0%}")
  if "--mp4" in sys.argv:
    import av
    out = sys.argv[sys.argv.index("--mp4") + 1]
    with av.open(out, "w") as c:
      st = c.add_stream("h264", rate=25); st.width = st.height = 512; st.pix_fmt = "yuv420p"
      for f in frames:
        for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")): c.mux(p)
      for p in st.encode(): c.mux(p)
    print("wrote", out)
