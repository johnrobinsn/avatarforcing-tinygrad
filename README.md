# avatarforcing-tinygrad

[AvatarForcing](https://github.com/TaekyungKi/AvatarForcing) (Ki et al., CVPR 2026): a real-time, audio-driven
talking-head diffusion model, reimplemented in [tinygrad](https://github.com/tinygrad/tinygrad). Portrait + speech
→ 512×512 video at 25 fps, streaming, in one framework, with no PyTorch at runtime.

All four networks, each parity-tested against the PyTorch reference:

| Part | What it does | Parity vs PyTorch (fp32) |
|---|---|---|
| wav2vec2-base + audio projection | speech → per-frame audio features | ≤ 1.3e-5 |
| flow transformer + diffusion-forcing sampler | audio features → motion latents (streaming, KV cache, CFG) | ≤ 2.3e-5 over 7 blocks |
| motion encoder | portrait → appearance latent + feature maps | ≤ 1.6e-6 |
| warping StyleGAN2 decoder | latents → 512×512 frames | ≤ 5.5e-5 |

**On a base M5 MacBook Pro:** 214 ms per 10-frame block (realtime factor 0.53), on par with AvatarVoice's
MLX + PyTorch-Metal pipeline (210 ms). Per-frame SSIM against the fp32 PyTorch reference is 0.9979 mean / 0.9975 min,
with 100% of frames ≥ 0.995 (MLX pipeline: 0.9975 / 0.9943 / 89%).

**On an RTX 5090** (Thunderbolt eGPU, `DEV=NV`, same code): 83 ms per block (realtime factor 0.21), same SSIM.

## Use

```bash
uv sync --extra eval
```

```python
import avatarforcing_tinygrad  # before tinygrad: sets macOS/Winograd defaults
from avatarforcing_tinygrad.pipeline import AvatarPipeline

pipe = AvatarPipeline("path/to/pretrained_dir")   # flow_transformer.pth, motion_autoencoder.pth, wav2vec2-base-960h/
pipe.set_reference(portrait_uint8_512x512x3)
wa = pipe.audio_features(pcm_16k_float32)
for frames, timing in pipe.stream(wa):           # (k, 512, 512, 3) uint8: 50 primer frames, then 10 per block
    ...
```

Run with `JITBEAM=2` for searched kernels. The first run on a machine spends several minutes searching (mostly the
decoder's 512² convs); results are cached on disk.

Weights: the authors' release (see AvatarForcing's `download_weights.sh`) plus `facebook/wav2vec2-base-960h`.

## Layout

- `avatarforcing_tinygrad/flow.py`, `sampler.py`: flow transformer and streaming sampler. `FastSampler` captures each
  block (8 denoising steps with CFG + KV update) as one TinyJit.
- `audio.py`: wav2vec2 + projection. `motion.py`: encoder + decoder (channels-last `grid_sample`, blur-first
  upsampling). `pipeline.py`: everything together.
- `tests/`: parity tests against fixtures from the PyTorch reference (`scripts/make_*fixtures.py`, run with a
  PyTorch environment that has the AvatarForcing code). They read the weights from
  `../AvatarVoice/avatarforcing/pretrained_dir`, or from `AF_PRETRAINED` (audio), `AF_FLOW_PTH` and `AF_MOTION_PTH`.
- `scripts/run_stream.py`: end-to-end timing + per-frame SSIM vs the PyTorch reference (`make_e2e_reference.py`).
  `bench_flow.py`, `bench_decoder.py`: per-part timing.

## License

CC BY-NC 4.0 (non-commercial), the same as AvatarForcing; see [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE).
