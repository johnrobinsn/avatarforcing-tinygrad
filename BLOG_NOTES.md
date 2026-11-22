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

## The audio encoder: wav2vec2-base + AvatarForcing's projection

- HF `model.safetensors` loads directly (`safe_load`). The positional conv uses the legacy weight-norm keys
  (`weight_g` (1,1,128) and `weight_v`), folded at load as `w = g·v/‖v‖` with the norm per kernel position.
  **Gotcha:** doing that arithmetic on tensors still on tinygrad's DISK device (lazy views into the safetensors file)
  fails with `unsupported size in bitcast`. Move them to the GPU first.
- wav2vec2's `"gelu"` is exact (erf); tinygrad's `.gelu()` is the tanh approximation. Use `0.5·x·(1+erf(x/√2))`.
- AvatarForcing resamples the 50 Hz conv features to 25 fps *before* the transformer (`F.interpolate(linear,
  align_corners=True)`), uses all 12 layer outputs (layer-major per frame, 9216-dim) → Linear → LayerNorm → SiLU,
  and replicate-pads short audio to `n_frames × 640` samples.
- Parity on 5.4 s and 2.0 s of real speech: layer outputs ≤ 1.2e-4, projected features ≤ 1.3e-5.

## The motion autoencoder (LIA encoder + warping StyleGAN2 decoder)

Ported with the exact rewrites the MLX port validated in `decoder_fast_torch.py`:
- modulated conv = `conv(x·style, W)·demod`, one shared weight instead of grouped per-sample weights;
- `upfirdn2d` as depthwise convs;
- the Direction QR (of a parameter) precomputed in numpy;
- equalised-learning-rate scales folded into the weights at load;
- demodulation's `ΣW²` precomputed.

Parity: encoder ≤ 7e-7 at every scale, decoded 512×512 frames ≤ 3e-5.

**grid_sample, and why layout matters.** tinygrad has no `grid_sample`, so it's 4 gathers (the bilinear corners) with
zero-padding masks. tinygrad lowers `gather` to a real indexed load, but layout decides its speed: gathering from NCHW
(each sampled pixel's 32 channels are an image apart) took 13.8 ms at 256² × 32 ch × 10 frames. Gathering from
channels-last (one contiguous 64-byte run per pixel) took **1.0 ms**, 14× faster; 3.6 ms per corner at 512².
The encoder's features are fixed per portrait, so they're converted to channels-last once.

**Decoder speed** (10 frames at 512², fp16, M5, JITBEAM=2; target: AvatarVoice's tuned torch-MPS decoder, 150 ms):

| Version | ms / block |
|---|---|
| straight port | 248 |
| + `WINO=1` (tinygrad's Winograd for 3×3 stride-1 convs) | 217 |
| + blur-first upsampling (below) | **162** |

Profiling showed the time in 3×3 convs. The worst were the up-sampling *transposed* convs, whose output is 2H+1
(odd sizes again: `r_513_...`, `r_8_5_257_...`) and which Winograd doesn't cover. **Blur-first upsampling** is an exact
reordering: a stride-2 transposed conv is `zero-insert(x) ⊛ W`, StyleGAN2 then blurs, and convolutions commute. So
`zero-insert(x) ⊛ blur ⊛ W` is an (uncropped, 2H+2) blur-upsample followed by an ordinary *valid* 3×3 conv with the
spatially flipped kernel. It's 4× the multiply-adds, but every conv becomes an even-sized stride-1 3×3 that Winograd
handles. The first try cropped the upsample to 2H and failed at the borders; searching offsets on a small tensor showed
the interior matched and the edges needed the uncropped 2H+2 map. Parity is unchanged (≤ 2.9e-5).

(The decoder's one-time BEAM search is long: 7–12 minutes, for 512² conv kernels.)

## End to end: portrait + speech → video, all tinygrad (M5)

Same inputs as an fp32 PyTorch CPU reference (`scripts/make_e2e_reference.py`): `data/rumi.jpg`, 5.4 s of speech,
identical noise; 130 frames. tinygrad re-encodes the speech with its own wav2vec2.

| | Steady block (10 frames) | SSIM vs fp32 PyTorch (mean / min / frames ≥ 0.995) |
|---|---|---|
| AvatarVoice MLX pipeline (MLX flow fp32 + torch-MPS decoder fp16) | 210 ms | 0.9975 / 0.9943 / 89% |
| **tinygrad (flow fp16 + decoder fp16)** | **214 ms** (51 flow + 163 decode) | **0.9979 / 0.9975 / 100%** |

Realtime factor 0.53 (the budget is 400 ms per 10 frames at 25 fps). Same speed as the hybrid MLX/torch pipeline,
better fidelity to the reference, and one framework instead of two. One block in each run spiked to ~540 ms; to
investigate. Side by side, tinygrad and PyTorch frames are visually indistinguishable (`data/compare_frame70.png`).

**The ~540 ms spike was Python's garbage collector.** One block in 20–40 stalled by 100–500 ms, at a fixed block index
per run (deterministic, so not thermal). `gc.freeze()` after warm-up moved it, `gc.disable()` removed it: the cyclic
collector's full pass over tinygrad's large object graph (UOps, captured JITs). `AvatarPipeline.stream` now freezes
existing objects and pauses collection while streaming. Refcounting still frees almost everything. Max block on the
M5 dropped from ~540 to 214.9 ms (median 213.7). Every real-time tinygrad loop probably wants this.

## RTX 5090 (Thunderbolt eGPU, same code)

Old tinygrad commit `33cd373a` (the last with the macOS eGPU path), `DEV=NV:CC`, JITBEAM=2. Weights copied to a
writable directory (that commit opens weights read-write).

Parity: every test passes on NV. Flow loop ≤ 1.7e-5 over primer + 6 blocks, wav2vec2 features ≤ 1.9e-5, encoder
≤ 1.5e-6, decoded frames 8.2e-5.

| | Flow (steady block) | Decoder (10 frames 512²) | Block total | Realtime factor | SSIM mean / min / ≥ 0.995 |
|---|---|---|---|---|---|
| M5 (Metal) | 50 ms | 163 ms | 214 ms | 0.53 | 0.9979 / 0.9975 / 100% |
| RTX 5090 (NV, eGPU) | 62 ms | **22 ms** | **83 ms** | **0.21** | 0.9979 / 0.9976 / 100% |

- The decoder, compute-bound 512² convs, is **7.4× faster** on the 5090. Same Winograd + blur-first code, kernels
  re-searched for the new GPU.
- The flow transformer is *slower* on the 5090 than on the M5. A block is ~2,170 small kernels (24 tokens per pass),
  and BEAM'd kernels are ~25–40 µs each, mostly launch latency, even for 8 MB matmuls. That's the regime where a big
  GPU on the far end of a Thunderbolt link doesn't help, and where fusing more (or batching more frames per pass)
  would.
- Without BEAM the 5090 flow block is 120 ms: the default skinny-matmul kernels reach only ~26 GB/s.
- **Gotcha: the process that runs the BEAM search stays slow.** The first e2e run (searching from scratch) measured
  flow at 242 ms per block. The host spent ~190 ms per block in HCQ signal waits. Fresh processes using the cached
  kernels: 55 ms (bench) / 62 ms (in the pipeline). So benchmark in a second process after the search.
