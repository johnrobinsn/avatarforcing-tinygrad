"""Dump PyTorch reference tensors for the parity tests. Runs with an interpreter that has the AvatarForcing reference
code's dependencies (torch, omegaconf, timm), e.g. AvatarVoice's venv:

  PYTHONDONTWRITEBYTECODE=1 /path/to/AvatarVoice/.venv/bin/python scripts/make_fixtures.py /path/to/AvatarVoice/avatarforcing

The reference package is only imported, never modified (no .pyc written with PYTHONDONTWRITEBYTECODE=1).
Writes fixtures/flow.npz. Everything runs in float32 on the CPU.
"""
import pathlib
import sys
import types

import numpy as np
import torch

AF_PATH = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(AF_PATH))
from omegaconf import OmegaConf  # noqa: E402
import models.avatarforcing.flow_transformer as tft  # noqa: E402
from models import FlowMatchScheduler  # noqa: E402
from models.avatarforcing.AvatarForcing import AvatarForcing  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "flow.npz"


def load_model() -> tft.FlowTransformer:
  opt = OmegaConf.load(AF_PATH / "configs" / "inference.yaml"); opt.rank = "cpu"
  torch.manual_seed(0)
  m = tft.FlowTransformer(opt)
  sd = torch.load(AF_PATH / "pretrained_dir" / "flow_transformer.pth", map_location="cpu", weights_only=True)
  sd = {k[len("flow_transformer."):]: v for k, v in sd.items() if k.startswith("flow_transformer.")}
  params = dict(m.named_parameters())  # parameters only, like inference.py:load_ckpt (the stored masks are inverted)
  with torch.no_grad():
    for k, p in params.items(): p.copy_(sd[k])
  for blk in m.blocks: blk.attn.freqs_cis = tft.precompute_freqs_cis(blk.attn.head_dim, 65536)
  return m.eval()


def audio_feats(r, B, L, dim=512):
  x = r.standard_normal((B, L, dim)).astype(np.float32)
  return (x / (1 + np.exp(-x))).astype(np.float32)  # shaped like Linear -> LayerNorm -> SiLU output


def af_stub(T, nfe=10, a_cfg_scale=2.0):
  """AvatarForcing's own sampling methods bound to a minimal object, so the reference is the real code."""
  s = types.SimpleNamespace(opt=T.opt, rank="cpu", flow_transformer=T)
  s.num_frames_for_clip, s.num_frames_per_block = int(T.opt.sec * T.opt.fps), T.opt.num_frames_per_block
  s.scheduler = FlowMatchScheduler(num_steps=1000, shift=1, sigma_min=0.0, extra_one_step=False)
  s.scheduler.set_timesteps(T.opt.num_train_timestep, training=True)
  s.denoising_step_list = torch.tensor(np.linspace(T.opt.num_train_timestep, 0, nfe - 1).tolist())
  for name in ("solve_cfg", "solve_closed", "prepare_cfg_condition", "update_kv_cache", "initialize_kv_cache"):
    setattr(s, name, types.MethodType(getattr(AvatarForcing, name), s))
  s.a_cfg_scale = a_cfg_scale
  return s


@torch.inference_mode()
def main(n_blocks=6):
  T, r, out = load_model(), np.random.default_rng(3), {}
  t = torch.from_numpy

  # --- single forward passes (B=2, i.e. the CFG batch): primer N=50, steady N=12 with cache read + update
  B, start, ts = 2, 98, np.linspace(1000, 0, 9).tolist()
  x50, x12 = r.standard_normal((B, 50, 512)).astype(np.float32), r.standard_normal((B, 12, 512)).astype(np.float32)
  wa50, wa12, wr = audio_feats(r, B, 50), audio_feats(r, B, 12), r.standard_normal((B, 512)).astype(np.float32)
  kv0 = [[r.standard_normal((B, 8, n, 128)).astype(np.float32) for _ in range(4)] for n in [38] * 8]  # self k,v ; cross k,v
  for i in range(8): kv0[i][2], kv0[i][3] = kv0[i][2][:, :, :2], kv0[i][3][:, :, :2]
  z50, z12 = torch.zeros(B, 50, 512), torch.zeros(B, 12, 512)
  c50, c12 = T.compute_condition(t(wa50), z50, z50), T.compute_condition(t(wa12), z12, z12)
  ada50, ada12 = T.precompute_timestep_adaLN(ts, B, 50, "cpu", 0), T.precompute_timestep_adaLN(ts, B, 10, "cpu", 2)
  fc = T.blocks[0].attn.freqs_cis
  out.update(fw_x50=x50, fw_x12=x12, fw_wa50=wa50, fw_wa12=wa12, fw_wr=wr, fw_start=np.array(start), fw_ts=np.array(ts))
  out["fw_c50"] = c50.numpy()
  out["fw_primer"] = T.forward_with_precomputed(t(x50), c50, ada50[2], T.compute_wr_embedded(t(wr), 50), fc[0:50], None, False).numpy()
  kv = [({"k": t(a.copy()), "v": t(b.copy())}, {"k": t(c.copy()), "v": t(d.copy())}) for a, b, c, d in kv0]
  out["fw_steady"] = T.forward_with_precomputed(t(x12), c12, ada12[5], T.compute_wr_embedded(t(wr), 12),
                                                fc[start:start + 12], kv, True).numpy()
  for i in range(8):
    out[f"fw_kv0_{i}"] = np.stack([np.concatenate([kv0[i][0], kv0[i][1]], 0)])  # (1, 2B, 8, 38, 128) self k|v
    out[f"fw_kv0x_{i}"] = np.stack([np.concatenate([kv0[i][2], kv0[i][3]], 0)])
    out[f"fw_kv1_self_k_{i}"], out[f"fw_kv1_self_v_{i}"] = kv[i][0]["k"].numpy(), kv[i][0]["v"].numpy()
    out[f"fw_kv1_cross_k_{i}"], out[f"fw_kv1_cross_v_{i}"] = kv[i][1]["k"].numpy(), kv[i][1]["v"].numpy()

  # --- full streaming loop (B=1): primer + n_blocks steady blocks, AvatarForcing's own solve_cfg / update_kv_cache
  af = af_stub(T)
  clip, blk = af.num_frames_for_clip, af.num_frames_per_block
  wa, wr1 = audio_feats(r, 1, clip + blk * n_blocks), r.standard_normal((1, 512)).astype(np.float32)
  noises = [r.standard_normal((1, clip, 512)).astype(np.float32)] + [r.standard_normal((1, blk, 512)).astype(np.float32) for _ in range(n_blocks)]
  af.initialize_kv_cache(batch_size=1, dtype=torch.float32, device="cpu")
  zeros = lambda L: torch.zeros(1, L, 512)
  x_t = t(noises[0])
  pc = af.prepare_cfg_condition(t(wa[:, :clip]), zeros(clip), zeros(clip), t(wr1), seq_len=clip, context_len=0)
  for i, step_t in enumerate(af.denoising_step_list):
    x_t = af.solve_cfg(B=1, index=i, current_timestep=step_t, x_t=x_t, precomputed_c=pc[0], precomputed_wr=pc[1],
                       precomputed_adaLN=pc[2], start_pos=0, context_len=0, use_kv_cache=False, a_cfg_scale=af.a_cfg_scale, u_cfg_scale=1.0)
  af.update_kv_cache(final_latents=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2], start_pos=0)
  lat = [x_t.numpy()]
  for b in range(n_blocks):
    t_idx = clip + b * blk
    x_t = torch.cat([x_t[:, -2:], t(noises[b + 1])], dim=1)
    pc = af.prepare_cfg_condition(t(wa[:, t_idx - 2:t_idx + blk]), zeros(blk + 2), zeros(blk + 2), t(wr1), seq_len=blk, context_len=2)
    for i, step_t in enumerate(af.denoising_step_list):
      x_t = af.solve_cfg(B=1, index=i, current_timestep=step_t, x_t=x_t, precomputed_c=pc[0], precomputed_wr=pc[1],
                         precomputed_adaLN=pc[2], start_pos=t_idx - 2, context_len=2, use_kv_cache=True, a_cfg_scale=af.a_cfg_scale, u_cfg_scale=1.0)
    af.update_kv_cache(final_latents=x_t, precomputed_c=pc[0], precomputed_wr=pc[1], precomputed_adaLN=pc[2], start_pos=t_idx - 2)
    lat.append(x_t.numpy())
  out.update(loop_wa=wa, loop_wr=wr1, loop_n=np.array(n_blocks))
  for i, n in enumerate(noises): out[f"loop_noise_{i}"] = n
  for i, x in enumerate(lat): out[f"loop_latent_{i}"] = x
  OUT.parent.mkdir(exist_ok=True); np.savez(OUT, **out)
  print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB): primer {out['fw_primer'].shape}, steady {out['fw_steady'].shape}, "
        f"{len(lat)} loop blocks, last latent |x| max {np.abs(lat[-1]).max():.3f}")


if __name__ == "__main__":
  main()
