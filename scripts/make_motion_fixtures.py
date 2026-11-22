"""Dump PyTorch reference tensors for the motion autoencoder (LIA-style encoder + warping StyleGAN2 decoder).

  PYTHONDONTWRITEBYTECODE=1 /path/to/AvatarVoice/.venv/bin/python scripts/make_motion_fixtures.py /path/to/AvatarVoice/avatarforcing portrait.jpg

Writes fixtures/motion.npz: the portrait (512x512, [-1,1]), s_r, r_s = direction(fc(s_r)), the encoder's low-resolution
feature maps (8..64) plus stats for the larger ones, and 2 decoded frames from real flow latents. fp32 CPU.
"""
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

AF_PATH = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(AF_PATH))
from models.avatarforcing.generator import Generator  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_generator():
  g = Generator(512, 512, 20)
  sd = torch.load(AF_PATH / "pretrained_dir" / "motion_autoencoder.pth", map_location="cpu", weights_only=True)
  sd = {k[len("motion_autoencoder."):]: v for k, v in sd.items()}
  with torch.no_grad():
    for k, p in g.named_parameters(): p.copy_(sd[k])  # parameters only, like inference.py:load_ckpt
  return g.eval()


@torch.inference_mode()
def main():
  g = load_generator()
  img = Image.open(sys.argv[2]).convert("RGB")
  if img.size != (512, 512): img = img.resize((512, 512), Image.BICUBIC)
  x = (torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 * 2 - 1).unsqueeze(0)
  s_r, _, feats = g.enc(x, input_target=None)
  r_s = g.dec.direction(g.enc.fc(s_r))
  lat = torch.from_numpy(np.load(ROOT / "fixtures" / "flow.npz")["loop_latent_1"][:, 2:4])  # 2 real frames of motion
  s = (s_r.unsqueeze(1) + lat).reshape(2, -1)
  frames, _ = g.dec(s, alpha=None, feats=[f.repeat_interleave(2, 0) for f in feats])
  out = {"image": x.numpy(), "s_r": s_r.numpy(), "r_s": r_s.numpy(), "latents": lat.numpy(), "frames": frames.numpy()}
  for f in feats:
    n = f.shape[-1]
    if n <= 64: out[f"feat_{n}"] = f.numpy()
    out[f"featstat_{n}"] = np.array([f.mean().item(), f.std().item(), f.abs().max().item()])
  np.savez(ROOT / "fixtures" / "motion.npz", **out)
  print(f"s_r {tuple(s_r.shape)}, feats {[tuple(f.shape) for f in feats]}, frames {tuple(frames.shape)} "
        f"range [{frames.min():.2f}, {frames.max():.2f}]")


if __name__ == "__main__":
  main()
