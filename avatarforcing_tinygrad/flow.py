"""AvatarForcing's flow transformer and diffusion-forcing sampler, in tinygrad.

Module and parameter names follow the PyTorch checkpoint (`flow_transformer.*`), so it loads 1:1.
Shapes in the streaming loop (CFG batch 2B, B = 1):
  primer:  x (2, 50, 512) -> 50 latent frames, no KV-cache read; then a t=0 pass fills the caches
  steady:  x (2, 12, 512) = previous block's last 2 frames + 10 new ones; self-attention reads a 38-slot KV cache,
           cross-attention a 2-slot one; then a t=0 pass shifts the caches by 10 frames
"""
from __future__ import annotations

import math

import numpy as np
from tinygrad import Tensor, dtypes, nn

DIM_H, DIM_W, DIM_A, HEADS, DEPTH = 1024, 512, 512, 8, 8
HEAD_DIM = DIM_H // HEADS
CLIP, BLOCK, CTX = 50, 10, 2            # frames: primer window, new frames per block, overlap frames
SELF_CACHE, CROSS_CACHE = CLIP - BLOCK - 2, 2


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor: return x * (1 + scale) + shift


def layernorm(x: Tensor, eps: float = 1e-6) -> Tensor:
  """LayerNorm without affine parameters, computed in fp32."""
  return x.cast(dtypes.float).layernorm(eps=eps).cast(x.dtype)


# ---------------------------------------------------------------- masks and RoPE (numpy: tiny, fixed)

def self_mask() -> np.ndarray:
  """(50, 50) block-bidirectional causal mask with a 2-frame lookahead (make_block_bidir_causal_lookahead_mask)."""
  q, k = np.arange(CLIP)[:, None], np.arange(CLIP)[None, :]
  return ((k // BLOCK) < (q // BLOCK)) | (k <= q + 2)


def cross_mask_primer(expansion: int = 2) -> np.ndarray:
  """(50, 50) alignment mask: each frame attends to audio frames within +-2 (enc_dec_mask(...) == 0)."""
  q, k = np.arange(CLIP)[:, None], np.arange(CLIP)[None, :]
  return (k >= np.maximum(0, q - expansion)) & (k < q + expansion + 1)


def cross_mask_steady(expansion: int = 2) -> np.ndarray:
  """(12, 14) local mask over [2 cached + 12 new] audio frames (CrossAttention.cross_mask_local)."""
  q, k = np.arange(BLOCK + CTX)[:, None], np.arange(CROSS_CACHE + BLOCK + CTX)[None, :]
  return np.abs(k - (q + CROSS_CACHE)) <= expansion


def rope_table(start: int, n: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
  """cos, sin of shape (n, HEAD_DIM/2) for absolute positions start..start+n-1 (precompute_freqs_cis)."""
  freqs = 1.0 / (theta ** (np.arange(0, HEAD_DIM, 2)[: HEAD_DIM // 2].astype(np.float32) / HEAD_DIM))
  ang = np.outer(np.arange(start, start + n, dtype=np.float64), freqs.astype(np.float64))
  return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """Rotate interleaved (even, odd) channel pairs of x (B, H, N, D) by cos/sin (N, D/2), in fp32."""
  B, H, N, D = x.shape
  pair = x.cast(dtypes.float).reshape(B, H, N, D // 2, 2)
  re, im = pair[..., 0], pair[..., 1]
  return Tensor.stack(re * cos - im * sin, re * sin + im * cos, dim=-1).reshape(B, H, N, D).cast(x.dtype)


# ---------------------------------------------------------------- modules

class MultiheadAttention:
  """torch.nn.MultiheadAttention (batch_first, no masks) with its parameter names."""
  def __init__(self, dim: int, heads: int):
    self.heads = heads
    self.in_proj_weight, self.in_proj_bias = Tensor.zeros(3 * dim, dim), Tensor.zeros(3 * dim)
    self.out_proj = nn.Linear(dim, dim)

  def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    B, Nq, D = q.shape
    wq, wk, wv = self.in_proj_weight.chunk(3, 0)
    bq, bk, bv = self.in_proj_bias.chunk(3, 0)
    sh = lambda x: x.reshape(B, -1, self.heads, D // self.heads).transpose(1, 2)
    o = sh(q.linear(wq.T, bq)).scaled_dot_product_attention(sh(k.linear(wk.T, bk)), sh(v.linear(wv.T, bv)))
    return self.out_proj(o.transpose(1, 2).reshape(B, Nq, D))


class AudioMotionAttention:
  def __init__(self):
    self.motion_embedder = {0: nn.Linear(DIM_A, DIM_A), 1: nn.LayerNorm(DIM_A), 3: nn.Linear(DIM_A, DIM_A), 4: nn.LayerNorm(DIM_A)}
    self.dual_modal_attn, self.ln1 = MultiheadAttention(DIM_A, 4), nn.LayerNorm(DIM_A)
    self.user_agent_attn, self.ln2 = MultiheadAttention(DIM_A, 4), nn.LayerNorm(DIM_A)
    self.to_cond_user = nn.Linear(DIM_A, DIM_H)

  def __call__(self, x: Tensor, c: Tensor, agent_audio: Tensor) -> Tensor:
    """x: user audio (k/v), c: user motion (q), agent_audio: the avatar's audio features."""
    me = self.motion_embedder
    c = me[4](me[3](me[1](me[0](c)).silu())).silu()
    cross = self.ln1(c + self.dual_modal_attn(c, x, x)).silu()
    unified = self.ln2(agent_audio + self.user_agent_attn(agent_audio, cross, cross)).silu()
    return self.to_cond_user(unified)


class Attention:
  """Self-attention with RoPE, the block-causal mask and a rolling KV cache."""
  def __init__(self):
    self.qkv, self.proj = nn.Linear(DIM_H, 3 * DIM_H), nn.Linear(DIM_H, DIM_H)

  def __call__(self, x: Tensor, mask: Tensor, cos: Tensor, sin: Tensor, cache: tuple[Tensor, Tensor] | None):
    """Returns (output, (k_new, v_new)). With `cache` (steady state), keys are [38 cached | 12 new]."""
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    ka, va = (k, v) if cache is None else (cache[0].cat(k, dim=2), cache[1].cat(v, dim=2))
    o = q.scaled_dot_product_attention(ka, va, attn_mask=mask)
    return self.proj(o.transpose(1, 2).reshape(B, N, C)), (k, v)


class CrossAttention:
  """Attention from motion tokens to the audio condition, through a local window; 2-slot KV cache in steady state."""
  def __init__(self):
    self.q, self.kv, self.proj = nn.Linear(DIM_H, DIM_H), nn.Linear(DIM_H, 2 * DIM_H), nn.Linear(DIM_H, DIM_H)

  def kv_of(self, c: Tensor) -> tuple[Tensor, Tensor]:
    """Keys/values of the condition: constant across a block's denoising steps, so computed once per block."""
    k, v = self.kv(c).reshape(c.shape[0], c.shape[1], 2, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
    return k, v

  def __call__(self, x: Tensor, ckv: tuple[Tensor, Tensor], mask: Tensor, cache: tuple[Tensor, Tensor] | None):
    B, N, C = x.shape
    q = self.q(x).reshape(B, N, HEADS, HEAD_DIM).transpose(1, 2)
    k, v = ckv
    ka, va = (k, v) if cache is None else (cache[0].cat(k, dim=2), cache[1].cat(v, dim=2))
    o = q.scaled_dot_product_attention(ka, va, attn_mask=mask)
    return self.proj(o.transpose(1, 2).reshape(B, N, C)), (k, v)


class Mlp:
  def __init__(self): self.fc1, self.fc2 = nn.Linear(DIM_H, 4 * DIM_H), nn.Linear(4 * DIM_H, DIM_H)
  def __call__(self, x: Tensor) -> Tensor: return self.fc2(self.fc1(x).gelu())  # tanh-approximate GELU, as timm's


class DFoTBlock:
  def __init__(self): self.attn, self.cross_attn, self.mlp = Attention(), CrossAttention(), Mlp()

  def __call__(self, x, ada, ckv, mask, cross_mask, cos, sin, self_cache, cross_cache):
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada
    a, self_kv = self.attn(modulate(layernorm(x), shift_msa, scale_msa), mask, cos, sin, self_cache)
    x = x + gate_msa * a
    xc, cross_kv = self.cross_attn(layernorm(x), ckv, cross_mask, cross_cache)
    x = x + xc
    x = x + gate_mlp * self.mlp(modulate(layernorm(x), shift_mlp, scale_mlp))
    return x, self_kv, cross_kv


class TimestepEmbedder:
  def __init__(self): self.mlp = {0: nn.Linear(256, DIM_H), 2: nn.Linear(DIM_H, DIM_H)}

  def __call__(self, t: Tensor) -> Tensor:
    half = 128
    freqs = (-math.log(10000) * Tensor.arange(half) / half).exp()
    args = t.float().unsqueeze(-1) * freqs
    return self.mlp[2](self.mlp[0](args.cos().cat(args.sin(), dim=-1)).silu())


class FinalLayer:
  def __init__(self):
    self.adaLN_modulation = {1: nn.Linear(DIM_H, 2 * DIM_H)}
    self.linear = nn.Linear(DIM_H, DIM_W)


class FlowTransformer:
  def __init__(self):
    self.x_embedder = {"proj": nn.Linear(2 * DIM_W, DIM_H)}
    self.t_embedder = TimestepEmbedder()
    self.c_embedder = AudioMotionAttention()
    self.adaLN_modulation = {1: nn.Linear(DIM_H, 6 * DIM_H)}
    self.blocks = [DFoTBlock() for _ in range(DEPTH)]
    self.final_layer = FinalLayer()

  # ---- per-call conditioning (cheap; computed once per block)

  def adaLN(self, t: Tensor) -> tuple[list[Tensor], list[Tensor]]:
    """t: (..., L) per-token timesteps -> 6 shared block modulations and 2 final-layer ones, each (..., L, DIM_H)."""
    e = self.t_embedder(t).silu()
    return self.adaLN_modulation[1](e).chunk(6, dim=-1), self.final_layer.adaLN_modulation[1](e).chunk(2, dim=-1)

  def condition(self, wa: Tensor) -> Tensor:
    """CFG condition for audio features wa (B, L, 512): batch [null audio, wa], user audio/motion null -> (2B, L, 1024)."""
    wa_cat = wa.zeros_like().cat(wa, dim=0)
    null = wa_cat.zeros_like()
    return self.c_embedder(null, null, wa_cat)

  # ---- the network

  def cross_kv(self, c: Tensor) -> list[tuple[Tensor, Tensor]]:
    return [blk.cross_attn.kv_of(c) for blk in self.blocks]

  def __call__(self, x, c, wr, ada, final_ada, mask, cross_mask, cos, sin, caches=None, ckvs=None):
    """x (2B, N, 512) latents, c (2B, Nc, 1024) condition, wr (2B, 512) identity. caches: per block
    ((self_k, self_v), (cross_k, cross_v)) or None. ckvs: precomputed `cross_kv(c)` (optional).
    Returns (velocity (2B, N, 512), new per-block (self_kv, cross_kv))."""
    if ckvs is None: ckvs = self.cross_kv(c)
    x = self.x_embedder["proj"](x.cat(wr.unsqueeze(1).expand(x.shape[0], x.shape[1], wr.shape[-1]), dim=-1).cast(self.x_embedder["proj"].weight.dtype))
    new = []
    for i, blk in enumerate(self.blocks):
      sc, cc = (None, None) if caches is None else caches[i]
      x, skv, ckv = blk(x, ada, ckvs[i], mask, cross_mask, cos, sin, sc, cc)
      new.append((skv, ckv))
    shift, scale = final_ada
    return self.final_layer.linear(modulate(layernorm(x), shift, scale)), new
