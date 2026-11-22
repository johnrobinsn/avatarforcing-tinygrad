"""Dump PyTorch reference audio features (wav2vec2 + AvatarForcing audio projection) for the parity tests.

  PYTHONDONTWRITEBYTECODE=1 /path/to/AvatarVoice/.venv/bin/python scripts/make_audio_fixtures.py /path/to/AvatarVoice/avatarforcing clip.wav

Writes fixtures/audio.npz: for the full clip and a 2.0 s slice, the normalised PCM, frame count, the 1st and 12th
wav2vec2 layer outputs and the projected features wa. float32, CPU.
"""
import pathlib
import sys
import wave

import numpy as np
import torch

AF_PATH = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(AF_PATH))
from omegaconf import OmegaConf  # noqa: E402
from models.avatarforcing.AvatarForcing import AudioEncoder  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "audio.npz"


def load_wav(path):
  with wave.open(str(path)) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


@torch.inference_mode()
def main():
  opt = OmegaConf.load(AF_PATH / "configs" / "inference.yaml"); opt.rank = "cpu"
  opt.wav2vec_model_path = str(AF_PATH / "pretrained_dir" / "wav2vec2-base-960h")
  enc = AudioEncoder(opt)
  sd = torch.load(AF_PATH / "pretrained_dir" / "flow_transformer.pth", map_location="cpu", weights_only=True)
  enc.audio_projection.load_state_dict({k[len("audio_encoder.audio_projection."):]: v for k, v in sd.items() if k.startswith("audio_encoder.audio_projection.")})
  enc.eval()
  pcm_full = load_wav(sys.argv[2])
  out = {}
  for name, pcm in (("full", pcm_full), ("short", pcm_full[:32000])):
    pcm = ((pcm - pcm.mean()) / np.sqrt(pcm.var() + 1e-7)).astype(np.float32)  # Wav2Vec2FeatureExtractor
    n = int(np.ceil(len(pcm) * 25 / 16000))
    a = torch.from_numpy(pcm).unsqueeze(0)
    wa = enc.inference(a, seq_len=n)
    pad = a if a.shape[1] % (n * 640) == 0 else torch.nn.functional.pad(a, (0, n * 640 - a.shape[1]), mode="replicate")
    hs = enc.wav2vec2(pad, seq_len=n, output_hidden_states=True).hidden_states
    out.update({f"{name}_pcm": pcm, f"{name}_n": np.array(n), f"{name}_wa": wa.numpy(),
                f"{name}_h1": hs[1].numpy(), f"{name}_h12": hs[12].numpy()})
    print(f"{name}: {len(pcm) / 16000:.2f} s -> {n} frames, wa {tuple(wa.shape)}")
  np.savez(OUT, **out)
  print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
  main()
