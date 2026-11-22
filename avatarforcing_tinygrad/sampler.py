"""Diffusion-forcing sampling loop (AvatarForcing.inference_stream's latent path), eager reference version.

2-branch CFG [uncond, audio] (user audio/motion null, as in AvatarVoice). `solve_closed` runs in float64 in PyTorch;
its coefficients depend only on the timestep schedule, so they're computed once in float64 numpy and each step is
`x_next = a * x + b * v` (the same reformulation the MLX port uses).
"""
from __future__ import annotations

import numpy as np
from tinygrad import Tensor

from avatarforcing_tinygrad.flow import BLOCK, CLIP, CTX, FlowTransformer, cross_mask_primer, cross_mask_steady, rope_table, self_mask


class Schedule:
  def __init__(self, nfe: int = 10, num_train_timestep: int = 1000, a_cfg_scale: float = 2.0, skip_noop: bool = True):
    self.timesteps = np.linspace(num_train_timestep, 0, nfe - 1).tolist()  # AvatarForcing.denoising_step_list
    self.sched_sigmas = np.linspace(1.0, 0.0, num_train_timestep)          # FlowMatchScheduler(shift=1, sigma_min=0)
    self.sched_timesteps = self.sched_sigmas * num_train_timestep
    self.cfg = a_cfg_scale
    # a step whose timestep and next timestep are both 0 leaves every token unchanged: skip its forward pass
    self.steps = [i for i in range(len(self.timesteps)) if not (skip_noop and self.timesteps[i] == 0 and self.next_t(i) == 0)]

  def next_t(self, i: int) -> float: return self.timesteps[i + 1] if i < len(self.timesteps) - 1 else self.timesteps[i]

  def _sigma(self, t: np.ndarray) -> np.ndarray:
    idx = np.abs(self.sched_timesteps[None, :] - t[:, None]).argmin(axis=-1)
    return np.where(t == 0, 0.0, self.sched_sigmas[idx])

  def coefs(self, i: int, n_ctx: int, n_new: int) -> tuple[np.ndarray, np.ndarray]:
    """(a, b), each (1, n_ctx + n_new, 1), with x_next = a * x + b * v (solve_closed in float64)."""
    t = np.array([0.0] * n_ctx + [self.timesteps[i]] * n_new)
    tn = np.array([0.0] * n_ctx + [self.next_t(i)] * n_new)
    s_t, s_tp = self._sigma(t), self._sigma(tn)
    ratio = np.where(s_t > 0, s_tp / np.maximum(s_t, 1e-8), 0.0)
    c_x0 = (1.0 - s_tp) - ratio * (1.0 - s_t)
    a, b = ratio + c_x0, -c_x0 * s_t
    hist = (t == 0) & (tn == 0)
    a, b = np.where(hist, 1.0, a), np.where(hist, 0.0, b)
    return a.reshape(1, -1, 1).astype(np.float32), b.reshape(1, -1, 1).astype(np.float32)


class Sampler:
  """Streaming sampler: `prime` (first 50 frames), then `step` per 10-frame block. B = 1 (CFG batch 2)."""
  def __init__(self, model: FlowTransformer, schedule: Schedule | None = None):
    self.m, self.s = model, schedule or Schedule()
    self.mask_primer, self.mask_steady = Tensor(self_mask()), Tensor(self_mask()[-(BLOCK + CTX):])
    self.xmask_primer, self.xmask_steady = Tensor(cross_mask_primer()), Tensor(cross_mask_steady())
    self.caches = None

  def _denoise(self, x, c, wr2, n_ctx, n_new, mask, xmask, start, caches):
    cos, sin = (Tensor(a) for a in rope_table(start, n_ctx + n_new))
    for i in self.s.steps:
      t = Tensor(np.array([[0.0] * n_ctx + [self.s.timesteps[i]] * n_new] * 2, dtype=np.float32))
      ada, final = self.m.adaLN(t)
      v, _ = self.m(x.cat(x, dim=0), c, wr2, ada, final, mask, xmask, cos, sin, caches)
      v_u, v_a = v.chunk(2, dim=0)
      a, b = (Tensor(z) for z in self.s.coefs(i, n_ctx, n_new))
      x = (a * x + b * (v_u + self.s.cfg * (v_a - v_u))).realize()
    return x

  def _kv_pass(self, x, c, wr2, mask, xmask, start, caches):
    """The t=0 forward whose only purpose is the new keys/values (AvatarForcing.update_kv_cache)."""
    n = x.shape[1]
    cos, sin = (Tensor(a) for a in rope_table(start, n))
    ada, final = self.m.adaLN(Tensor.zeros(2, n))
    _, new = self.m(x.cat(x, dim=0), c, wr2, ada, final, mask, xmask, cos, sin, caches)
    return new

  def prime(self, wa: Tensor, wr: Tensor, noise: Tensor) -> Tensor:
    """wa (1, 50, 512) audio features, wr (1, 512) identity, noise (1, 50, 512) -> latents (1, 50, 512)."""
    c, wr2 = self.m.condition(wa), wr.cat(wr, dim=0)
    x = self._denoise(noise, c, wr2, 0, CLIP, self.mask_primer, self.xmask_primer, 0, None)
    new = self._kv_pass(x, c, wr2, self.mask_primer, self.xmask_primer, 0, None)
    # self cache: frames 10..47 (k_new[-40:-2]); cross cache: frames 46..47 (k_new[-4:-2])
    r = lambda t: t.contiguous().realize()
    self.caches = [((r(k[:, :, -40:-2]), r(v[:, :, -40:-2])), (r(ck[:, :, -4:-2]), r(cv[:, :, -4:-2]))) for (k, v), (ck, cv) in new]
    return x

  def step(self, wa: Tensor, wr: Tensor, prev: Tensor, noise: Tensor, start: int) -> Tensor:
    """wa (1, 12, 512) = audio frames [t-2, t+10); prev: previous latents (last 2 used); noise (1, 10, 512);
    start = t - 2. Returns (1, 12, 512): the 2 overlap frames + 10 new ones."""
    c, wr2 = self.m.condition(wa), wr.cat(wr, dim=0)
    x = prev[:, -CTX:].cat(noise, dim=1)
    x = self._denoise(x, c, wr2, CTX, BLOCK, self.mask_steady, self.xmask_steady, start, self.caches)
    new = self._kv_pass(x, c, wr2, self.mask_steady, self.xmask_steady, start, self.caches)
    # self cache: drop the oldest 10 frames, append the 10 new ones (not the 2 lookahead); cross: frames t+8..t+9
    self.caches = [((sk[:, :, BLOCK:].cat(k[:, :, :-2], dim=2).contiguous().realize(), sv[:, :, BLOCK:].cat(v[:, :, :-2], dim=2).contiguous().realize()),
                    (ck2[:, :, -4:-2].contiguous().realize(), cv2[:, :, -4:-2].contiguous().realize()))
                   for ((sk, sv), _), ((k, v), (ck2, cv2)) in zip(self.caches, new)]
    return x


class FastSampler(Sampler):
  """The same loop with each block captured as one TinyJit graph: condition, 8 denoising steps with CFG, the closed-form
  updates, the t=0 KV pass and the cache shift. Caches are persistent device buffers assigned in place; RoPE rows come
  in as inputs so `start` never forces a re-capture."""
  def __init__(self, model: FlowTransformer, schedule: Schedule | None = None):
    super().__init__(model, schedule)
    from tinygrad import TinyJit
    from avatarforcing_tinygrad.flow import CROSS_CACHE, DEPTH, HEAD_DIM, HEADS, SELF_CACHE
    z = lambda n: Tensor.zeros(2, HEADS, n, HEAD_DIM).contiguous().realize()
    self.buf = [((z(SELF_CACHE), z(SELF_CACHE)), (z(CROSS_CACHE), z(CROSS_CACHE))) for _ in range(DEPTH)]
    self.coef_primer = [tuple(Tensor(c).realize() for c in self.s.coefs(i, 0, CLIP)) for i in self.s.steps]
    self.coef_steady = [tuple(Tensor(c).realize() for c in self.s.coefs(i, CTX, BLOCK)) for i in self.s.steps]
    # the timestep modulations depend only on the fixed schedule: compute them once, here
    ada = lambda t: tuple([*(x.contiguous().realize() for x in a), *(x.contiguous().realize() for x in f)] for a, f in [self.m.adaLN(Tensor(t))])[0]
    self.ada_primer = [ada(np.full((2, CLIP), self.s.timesteps[i], np.float32)) for i in self.s.steps]
    self.ada_steady = [ada(np.array([[0.0] * CTX + [self.s.timesteps[i]] * BLOCK] * 2, np.float32)) for i in self.s.steps]
    self.ada0_primer, self.ada0_steady = ada(np.zeros((2, CLIP), np.float32)), ada(np.zeros((2, CTX + BLOCK), np.float32))
    self._prime_jit, self._step_jit = TinyJit(self._prime_graph), TinyJit(self._step_graph)

  def _block(self, x, c, wr2, mask, xmask, cos, sin, coefs, adas, ada0, caches):
    ckvs = self.m.cross_kv(c)  # the condition's keys/values: once per block, not once per denoising step
    for (a, b), ad in zip(coefs, adas):
      v, _ = self.m(x.cat(x, dim=0), c, wr2, ad[:6], ad[6:], mask, xmask, cos, sin, caches, ckvs)
      v_u, v_a = v.float().chunk(2, dim=0)
      x = a * x + b * (v_u + self.s.cfg * (v_a - v_u))
    _, new = self.m(x.cat(x, dim=0), c, wr2, ada0[:6], ada0[6:], mask, xmask, cos, sin, caches, ckvs)
    return x, new

  def _prime_graph(self, wa, wr, noise, cos, sin):
    x, new = self._block(noise, self.m.condition(wa), wr.cat(wr, dim=0), self.mask_primer, self.xmask_primer,
                         cos, sin, self.coef_primer, self.ada_primer, self.ada0_primer, None)
    upd = []
    for ((sk, sv), (ck, cv)), ((k, v), (k2, v2)) in zip(self.buf, new):
      upd += [sk.assign(k[:, :, -40:-2]), sv.assign(v[:, :, -40:-2]), ck.assign(k2[:, :, -4:-2]), cv.assign(v2[:, :, -4:-2])]
    return x.realize(*upd)

  def _step_graph(self, wa, wr, prev2, noise, cos, sin):
    x, new = self._block(prev2.cat(noise, dim=1), self.m.condition(wa), wr.cat(wr, dim=0), self.mask_steady,
                         self.xmask_steady, cos, sin, self.coef_steady, self.ada_steady, self.ada0_steady, self.buf)
    upd = []
    for ((sk, sv), (ck, cv)), ((k, v), (k2, v2)) in zip(self.buf, new):
      upd += [sk.assign(sk[:, :, BLOCK:].cat(k[:, :, :-2], dim=2)), sv.assign(sv[:, :, BLOCK:].cat(v[:, :, :-2], dim=2)),
              ck.assign(k2[:, :, -4:-2]), cv.assign(v2[:, :, -4:-2])]
    return x.realize(*upd)

  def prime(self, wa: Tensor, wr: Tensor, noise: Tensor) -> Tensor:
    cos, sin = (Tensor(a).realize() for a in rope_table(0, CLIP))
    return self._prime_jit(wa.clone().realize(), wr.clone().realize(), noise.clone().realize(), cos, sin)  # clone: JIT inputs must own their buffer

  def step(self, wa: Tensor, wr: Tensor, prev: Tensor, noise: Tensor, start: int) -> Tensor:
    cos, sin = (Tensor(a).realize() for a in rope_table(start, BLOCK + CTX))
    prev2 = Tensor(prev[:, -CTX:].numpy()).realize()  # own buffer (JIT inputs can't be views; see parakeet notes)
    return self._step_jit(wa.clone().realize(), wr.clone().realize(), prev2, noise.clone().realize(), cos, sin)
