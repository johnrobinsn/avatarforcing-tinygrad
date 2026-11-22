"""End-to-end PyTorch reference: portrait + speech -> all frames, fp32 on the CPU, fixed noise. For the SSIM check.

  PYTHONDONTWRITEBYTECODE=1 /path/to/AvatarVoice/.venv/bin/python scripts/make_e2e_reference.py \
      /path/to/AvatarVoice/avatarforcing portrait.jpg speech.wav [seed]

Writes data/e2e_reference.npz (gitignored; ~100 MB): noises, audio features, latents and uint8 frames.
Audio is normalised as in inference.py (Wav2Vec2FeatureExtractor); the clip is cut to whole blocks after the primer.
"""
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.argv, AF_PATH = sys.argv, pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(HERE))
import make_audio_fixtures as maf  # noqa: E402  (load_wav, and it sets up sys.path for the reference package)
import make_fixtures as mf  # noqa: E402
import make_motion_fixtures as mmf  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from models.avatarforcing.AvatarForcing import AudioEncoder  # noqa: E402
from PIL import Image  # noqa: E402

OUT = HERE.parent / "data" / "e2e_reference.npz"


@torch.inference_mode()
def main():
  seed = int(sys.argv[4]) if len(sys.argv) > 4 else 25
  opt = OmegaConf.load(AF_PATH / "configs" / "inference.yaml"); opt.rank = "cpu"
  opt.wav2vec_model_path = str(AF_PATH / "pretrained_dir" / "wav2vec2-base-960h")
  aenc = AudioEncoder(opt)
  sd = torch.load(AF_PATH / "pretrained_dir" / "flow_transformer.pth", map_location="cpu", weights_only=True)
  aenc.audio_projection.load_state_dict({k[len("audio_encoder.audio_projection."):]: v for k, v in sd.items() if k.startswith("audio_encoder.audio_projection.")})
  aenc.eval()
  pcm = maf.load_wav(sys.argv[3]); pcm = ((pcm - pcm.mean()) / np.sqrt(pcm.var() + 1e-7)).astype(np.float32)
  n = int(np.ceil(len(pcm) * 25 / 16000))
  wa = aenc.inference(torch.from_numpy(pcm).unsqueeze(0), seq_len=n).numpy()
  blocks = (n - 50) // 10
  wa = wa[:, :50 + 10 * blocks]

  g = mmf.load_generator()
  img = Image.open(sys.argv[2]).convert("RGB").resize((512, 512), Image.BICUBIC)
  x = (torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 * 2 - 1).unsqueeze(0)
  s_r, _, feats = g.enc(x, input_target=None)
  r_s = g.dec.direction(g.enc.fc(s_r)).numpy()

  T = mf.load_model(); af = mf.af_stub(T)
  r = np.random.default_rng(seed)
  noises = [r.standard_normal((1, 50, 512)).astype(np.float32)] + [r.standard_normal((1, 10, 512)).astype(np.float32) for _ in range(blocks)]
  t = torch.from_numpy
  af.initialize_kv_cache(batch_size=1, dtype=torch.float32, device="cpu")
  z = lambda L: torch.zeros(1, L, 512)
  lat, x_t = [], t(noises[0])
  pc = af.prepare_cfg_condition(t(wa[:, :50]), z(50), z(50), t(r_s), seq_len=50, context_len=0)
  for i, ts in enumerate(af.denoising_step_list):
    x_t = af.solve_cfg(B=1, index=i, current_timestep=ts, x_t=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2],
                       start_pos=0, context_len=0, use_kv_cache=False, a_cfg_scale=2.0, u_cfg_scale=1.0)
  af.update_kv_cache(final_latents=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2], start_pos=0)
  lat.append(x_t.numpy())
  for b in range(blocks):
    ti = 50 + 10 * b
    x_t = torch.cat([x_t[:, -2:], t(noises[b + 1])], dim=1)
    pc = af.prepare_cfg_condition(t(wa[:, ti - 2:ti + 10]), z(12), z(12), t(r_s), seq_len=10, context_len=2)
    for i, ts in enumerate(af.denoising_step_list):
      x_t = af.solve_cfg(B=1, index=i, current_timestep=ts, x_t=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2],
                         start_pos=ti - 2, context_len=2, use_kv_cache=True, a_cfg_scale=2.0, u_cfg_scale=1.0)
    af.update_kv_cache(final_latents=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2], start_pos=ti - 2)
    lat.append(x_t[:, 2:].numpy())
  latents = np.concatenate(lat, axis=1)  # (1, 50 + 10*blocks, 512)

  frames = []
  for i in range(0, latents.shape[1], 10):
    k = min(10, latents.shape[1] - i)
    s = (s_r.unsqueeze(1) + t(latents[:, i:i + k])).reshape(k, -1)
    img_k, _ = g.dec(s, alpha=None, feats=[f.repeat_interleave(k, 0) for f in feats])
    frames.append(((img_k.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy())
    print(f"decoded {i + k}/{latents.shape[1]} frames", flush=True)
  OUT.parent.mkdir(exist_ok=True)
  np.savez(OUT, wa=wa, r_s=r_s, latents=latents, frames=np.concatenate(frames), seed=np.array(seed), **{f"noise_{i}": v for i, v in enumerate(noises)})
  print(f"wrote {OUT}: {latents.shape[1]} frames ({latents.shape[1] / 25:.2f} s)")


if __name__ == "__main__":
  main()
