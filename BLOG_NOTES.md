# Blog notes: AvatarForcing in tinygrad

Running log of the port: findings, numbers, gotchas. Machine: MacBook Pro M5 (base), 32 GB; RTX 5090 eGPU later.
tinygrad master `7a829f31` (same pin as parakeet-tinygrad).

## What AvatarForcing is

AvatarForcing (Ki et al., CVPR 2026; https://github.com/TaekyungKi/AvatarForcing, CC BY-NC 4.0) generates a talking
head from a portrait plus speech, in real time. The pipeline:
- the portrait goes through a LIA-style motion encoder once;
- speech becomes wav2vec2 features (all 12 hidden layers → Linear 9216→512, LayerNorm, SiLU);
- a **flow-matching diffusion transformer** turns audio features into 512-dim motion latents in streaming blocks
  (diffusion forcing): a 50-frame primer, then 10 new frames per block, with 2 frames of overlap;
- a StyleGAN2-style warping decoder renders 512×512 frames.

In AvatarVoice it runs at 25 fps, so each 10-frame block has a 400 ms realtime budget.

The flow transformer (~150M parameters, fp32 checkpoint): 8 DFoT blocks, hidden 1024, 8 heads, adaLN-Zero
timestep conditioning. Self-attention uses RoPE (interleaved pairs) and a block-causal mask with a 2-frame lookahead
over a 38-slot rolling KV cache. Cross-attention to the audio condition uses a ±2-frame local window and a 2-slot
cache. Sampling: 9 timesteps (`linspace(1000, 0, 9)`), the last a no-op that's skipped, so 8 denoising steps, each a
2-branch CFG forward [no audio, audio] at scale 2. Then a t=0 pass refreshes the KV caches. So 9 forward passes per
block, each over 2 × 12 tokens.

## Reference and parity

- The reference is AvatarVoice's fork of the PyTorch code (with AvatarVoice's CFG-2 and KV-fold changes) and its
  venv, used read-only. `scripts/make_fixtures.py` imports it with `PYTHONDONTWRITEBYTECODE=1` (no `.pyc` written into
  the other repo) and drives AvatarForcing's **own** `solve_cfg` / `update_kv_cache` / `prepare_cfg_condition` through
  a stub object, like the MLX port's equivalence test. So the reference loop is the real code.
- tinygrad reads `flow_transformer.pth` directly (`torch_load`): 152 tensors, names mirrored 1:1. **The checkpoint's
  two stored mask buffers are the inverse of the masks the code builds**, and inference never loads them, so the
  loader skips them (found by the MLX port; it matters for anyone loading with `strict=True`).
- The design follows the MLX port, which is already verified against PyTorch:
  - `solve_closed`'s float64 maths become precomputed per-step `(a, b)` with `x_next = a·x + b·v`;
  - the no-op final step is skipped;
  - RoPE uses the real-valued interleaved-pair form.

Parity, fp32 on Metal vs PyTorch fp32 CPU (`tests/test_flow_parity.py`):

| Check | Max error (relative to max(1, \|ref\|)) |
|---|---|
| audio/motion condition c | 7.8e-8 |
| primer forward, N=50 | 1.5e-6 |
| steady forward, N=12 + KV cache read | 3.9e-6 |
| KV caches after update (blocks 0, 7) | ≤ 9e-6 |
| full streaming loop, primer + 6 blocks | ≤ 2.3e-5 |

**Gotcha: boolean vs float masks.** The first standalone forward tests failed (error 0.2) while the whole loop
passed. The test harness turned the masks into float32, and tinygrad's `scaled_dot_product_attention`, like
PyTorch's, treats a float mask as an *additive* bias. So masked keys got +0 and allowed ones +1, instead of −∞ and 0.
Bool masks fixed it.

## Speed (M5, steady block = 10 new frames; MLX port numbers from AvatarVoice's MLX_PERF.md, same machine type)

| Version | Steady block | Primer (50 frames) |
|---|---|---|
| MLX port, fp32 (AvatarVoice's default) | 58 ms | 68 ms |
| MLX port, bf16 | 37.5 ms | 52 ms |
| tinygrad fp32, whole block in one TinyJit, BEAM=2 | 84 ms | 126 ms |
| tinygrad fp16, same | 49 ms | 102 ms |
| + adaLN precomputed, cross-attn K/V once per block | **45 ms** (42–47) | 89–96 ms |

- **One block = one graph.** `FastSampler` captures the condition, 8 denoising steps with CFG, the closed-form updates,
  the t=0 KV pass and the cache shift as a single TinyJit. The KV caches are persistent device buffers updated with
  `assign`, and the RoPE cos/sin rows are inputs, so the moving `start_pos` never re-captures.
- **Precompute what doesn't change.** The timestep modulations depend only on the fixed schedule, so they're computed
  once at startup. The cross-attention keys/values depend only on the block's audio condition, so they're computed once
  per block instead of in all 9 passes.
- **Weight-bandwidth bound.** 24 tokens × ~130M fp16 weights per pass × 9 passes ≈ 2.3 GB per block. A
  micro-benchmark shows 8 chained FFN layers at 87 GB/s inside one graph (~58% of peak), and a lone skinny matmul
  at only 18 GB/s (launch-bound). The remaining gap to the ~15 ms floor is small kernels and skinny-matmul efficiency.
- Occasional single-block spikes (161, 83 ms in a 40-block run) and a slow drift to ~50 ms late in long runs. Not
  yet explained (host-side? thermal?).
- The same JIT-input-as-view bug as in parakeet-tinygrad: slices passed into the JIT must be `.clone()`d.

## Precision

Latent relative-RMS error vs the fp32 PyTorch reference over primer + 6 blocks:

| dtype | per-block error |
|---|---|
| fp16 | 0.09%, 0.14%, 0.23%, 0.47%, 0.47%, 0.42%, 0.51% |
| bf16 | 0.88%, 1.00%, 1.04%, 0.55%, 1.27%, 1.34%, 2.02% |

fp16 drifts ~4× less than bf16, the same pattern as Parakeet. The MLX port kept fp32 as its default because bf16
cost visible quality (per-frame SSIM 0.9975 → 0.976 against fp32). So the like-for-like comparison is tinygrad fp16
(~45 ms) against MLX's fp32 default (58 ms), pending an SSIM check once the decoder is ported.
