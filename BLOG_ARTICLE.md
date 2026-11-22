# A real-time talking-head diffusion model, entirely in tinygrad

*Draft. Measured 2026-11-22 on a base MacBook Pro M5 (32 GB) and an RTX 5090 in a Thunderbolt dock on the same Mac.
Code: [avatarforcing-tinygrad](https://github.com/johnrobinsn/avatarforcing-tinygrad) (CC BY-NC 4.0, like the model).*

## TL;DR

[AvatarForcing](https://github.com/TaekyungKi/AvatarForcing) (Ki et al., CVPR 2026) turns a portrait and a stream of
speech into a lip-synced talking head, in real time. It's the face of
[AvatarVoice](https://www.storminthecastle.com/posts/avatar-voice/), my voice-chat avatar. On a Mac, AvatarVoice has
so far run it on two frameworks: the diffusion transformer in MLX, and the 512×512 frame decoder in PyTorch's Metal
backend (MLX's convolutions were too slow for it). This post moves **all of it** to [tinygrad](https://github.com/tinygrad/tinygrad):
the audio encoder, the diffusion transformer and its streaming sampler, the portrait encoder and the frame decoder.

| | AvatarVoice today (MLX + torch-Metal) | tinygrad, everything |
|---|---|---|
| Per 10-frame block (budget: 400 ms) | 210 ms | **214 ms** |
| SSIM vs the fp32 PyTorch reference (mean / min) | 0.9975 / 0.9943 | **0.9979 / 0.9975** |
| Frames with SSIM ≥ 0.995 | 89% | **100%** |
| Frameworks | 2 | **1** |
| RTX 5090 eGPU, same code | — | **83 ms per block**, same SSIM |

Same speed, a closer match to the reference, one framework. And the same code runs 2.6× faster on an RTX 5090. It's the second port in the series, after
[Parakeet speech recognition](#), and the reasons for doing it in tinygrad are the same: one small stack I can read end
to end, BEAM-searched kernels, and the same model code on Apple's GPU and NVIDIA's.

## What's in the box

AvatarForcing is four networks:

1. **wav2vec2-base** turns 16 kHz speech into features. AvatarForcing resamples them to 25 fps and squeezes all 12
   layers (9,216 numbers per frame) through a small projection to 512.
2. **A LIA-style motion encoder** encodes the portrait once: an appearance latent plus feature maps at every scale
   from 8×8 to 512×512.
3. **A flow-matching diffusion transformer** (8 blocks, ~150M parameters) generates motion latents in streaming blocks
   ("diffusion forcing"): a 50-frame primer, then 10 new frames per block with 2 frames of overlap. Self-attention
   uses RoPE and a block-causal mask over a rolling 38-frame KV cache; cross-attention reads the audio through a
   ±2-frame window. Each block is 8 denoising steps, each a 2-way classifier-free-guidance batch, plus one pass to
   refresh the caches: **9 forward passes per 10 frames.**
4. **A StyleGAN2-style decoder** renders each frame: modulated convolutions up to 512×512, and at every scale it
   *warps* the portrait's feature maps with a predicted flow field (`grid_sample`).

At 25 fps a 10-frame block must take under 400 ms, everything included.

## Parity first

Every piece is tested against the PyTorch reference, with fixtures produced by the reference code itself.
For the sampling loop, the reference is AvatarForcing's own `solve_cfg` / `update_kv_cache` methods, driven through a
stub object (a trick from the MLX port). tinygrad reads the `.pth` checkpoints directly, no torch.

| Part | Max error vs PyTorch fp32 |
|---|---|
| wav2vec2 + projection, real speech | 1.3e-5 |
| transformer forward, primer and streaming with KV cache | ≤ 3.9e-6 |
| full streaming loop, primer + 6 blocks | 2.3e-5 |
| portrait encoder, all scales | 7e-7 |
| decoded 512×512 frames | 3e-5 |

Things that bit along the way:
- **The checkpoint's stored attention masks are inverted** relative to the masks the code builds. Inference never
  loads them, so a strict loader must skip them.
- **Float vs boolean masks.** My first standalone attention test failed while the whole loop passed. The test
  harness had turned the masks into float32, and `scaled_dot_product_attention` treats a float mask as an additive
  bias. So "masked" keys got +0 and allowed keys +1.
- **Weight-norm on the disk device.** wav2vec2's positional conv stores `weight_g`/`weight_v`. Folding them is easy,
  but not while the tensors are still lazy views into the safetensors file ("unsupported size in bitcast").
- **Exact GELU.** wav2vec2's `"gelu"` is the erf form; tinygrad's `.gelu()` is the tanh approximation.

## The diffusion transformer: one block, one graph

The streaming loop is fiddly in eager code: a KV cache that shifts by 10 frames every block, RoPE positions that move,
two mask shapes. In tinygrad the whole block becomes **one TinyJit graph**: the audio condition, 8 denoising steps
with CFG, the closed-form update, the cache-refresh pass and the cache shift. The KV caches are persistent device
buffers updated with `assign`. The RoPE rows come in as inputs, so the moving position never forces a re-capture.

Two pieces of "don't recompute what can't change":
- the timestep modulations depend only on the fixed noise schedule: compute them once, at startup;
- the cross-attention keys and values depend only on the block's audio: compute them once per block, not in all 9
  passes.

The solver's float64 maths (no fp64 on Apple GPUs) becomes precomputed coefficients, as in the MLX port.

**Precision.** The MLX port defaults to fp32 because bf16 visibly hurt quality: the diffusion sampler amplifies its
rounding. fp16 has 3 more mantissa bits than bf16. Over primer + 6 blocks, its latents drift 0.1–0.5% from the fp32
reference against bf16's 0.9–2%. So the tinygrad pipeline runs the transformer in fp16 at **~45–51 ms per block**,
against 58 ms for MLX fp32, with better end-to-end fidelity than MLX's fp32 setup (see the SSIM numbers above).

At 24 tokens per forward pass this part is bound by weight bandwidth: about 2.3 GB of fp16 weights read per block.
Inside one graph tinygrad's skinny matmuls reach ~87 GB/s, ~58% of the M5's peak. That leaves headroom.

## The decoder: grid_sample and a commutativity trick

The decoder is where MLX gave up: its convolutions were 7× slower than PyTorch's Metal backend at 512×512, so
AvatarVoice kept PyTorch for this part. With hand-tuned rewrites, fp16 and `torch.compile`, it takes 150 ms per block
there.

**grid_sample from gathers.** tinygrad has no `grid_sample`, so it's four gathers (the bilinear corners). tinygrad
compiles `gather` to a real indexed load, but layout matters enormously. Gathering from NCHW, where each pixel's 32
channels are a whole image apart, took 13.8 ms at 256². From channels-last, one contiguous 64-byte run per pixel, it
took **1.0 ms**. The portrait's feature maps are fixed, so they're converted to channels-last once.

**The convolutions.** The straight port took 248 ms. Profiling put the time in 3×3 convs, worst of all the up-sampling
transposed convs: their output is an odd 2H+1 pixels wide, which tiles badly, and Winograd doesn't apply to them.
- `WINO=1` (tinygrad's Winograd for 3×3 stride-1 convs) took it to 217 ms.
- Then: StyleGAN2 up-samples with a stride-2 transposed conv and *then* blurs. A transposed conv is
  "zero-insert, then convolve", and **convolutions commute**. So the blur can go first, and the up-sampling conv
  becomes an ordinary stride-1 3×3 conv (with the kernel flipped) on an even-sized map. It's 4× the multiply-adds,
  but now Winograd-eligible: **162 ms**, close to PyTorch-Metal's 150. (My first attempt cropped the up-sampled map
  and broke the borders. A brute-force offset search on a tiny tensor showed the interior was right and the edges
  needed the uncropped map.)

## End to end

Portrait + 5.4 s of speech, the same noise as an fp32 PyTorch reference run:

- **214 ms per 10-frame block** on the M5 (51 transformer + 163 decoder): realtime factor 0.53, level with AvatarVoice's
  two-framework pipeline.
- **SSIM 0.9979 mean, 0.9975 worst frame, 100% of frames ≥ 0.995.** Side by side, the frames are indistinguishable
  from PyTorch's.

**One stall per run, and the fix.** Each run had one block at ~540 ms, always at the same block index, so it wasn't
thermal. `gc.disable()` made it disappear: Python's cyclic garbage collector was doing a full pass over tinygrad's
object graph (UOps, captured graphs). The pipeline now freezes the objects that exist after warm-up and pauses
collection while streaming (reference counting still frees almost everything). Worst block: 540 → 215 ms. Any
real-time loop on tinygrad probably wants the same three lines.

## Same code, RTX 5090

The same repo, on an RTX 5090 in a Thunderbolt dock on the same Mac (`DEV=NV`, tinygrad's own NVIDIA driver, kernels
re-searched for the new GPU):

| | Flow transformer | Decoder | Per 10-frame block | Realtime factor | SSIM mean / min |
|---|---|---|---|---|---|
| M5 | 50 ms | 163 ms | 214 ms | 0.53 | 0.9979 / 0.9975 |
| RTX 5090 | 62 ms | **22 ms** | **83 ms** | **0.21** | 0.9979 / 0.9976 |

Every parity test passes there too. The two halves behave in opposite ways:
- **The decoder is 7.4× faster.** 512×512 convolutions are compute, and a 5090 has a lot of it. The same blur-first
  and Winograd code, re-tuned by BEAM, needs nothing NVIDIA-specific.
- **The transformer is a little slower than on the M5.** A block is ~2,170 small kernels over 24 tokens, and each
  costs 25–40 µs, mostly launch latency. That's the regime where a big GPU behind Thunderbolt doesn't help; fewer,
  larger kernels would.

One trap: the process that runs the BEAM search stays slow afterwards (242 ms per flow block, the host stuck in
signal waits). Fresh processes using the cached kernels run at 62 ms. Benchmark after the search, not during it.

## Honest limits and what's next

- First-run kernel search takes minutes (the decoder's 512² convs). It's cached afterwards, but there's no
  graph-pickle cache yet like the Parakeet port's.
- The transformer is at ~58% of memory bandwidth on the M5, and launch-bound on the 5090: fusing it into fewer kernels
  is the next win on both. The decoder could go further on the M5 (fused modulation, channels-last convs).
- The 5090 runs on an older tinygrad commit: master dropped the macOS eGPU path.

Next in the series: the TTS, then turn-taking, then everything together as **TinyAvatar**.

## Credits

AvatarForcing: Ki, Jang, Jo, Yoon, Hwang (CVPR 2026), CC BY-NC 4.0. wav2vec2: Meta (Apache-2.0). The streaming
changes come from the AvatarVoice fork; the float64-free sampler and decoder rewrites follow AvatarVoice's MLX port.
