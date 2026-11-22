"""End-to-end AvatarForcing in tinygrad: portrait + speech -> streamed 512x512 frames.

  pipe = AvatarPipeline(pretrained_dir)        # flow fp16, decoder fp16 by default
  pipe.set_reference(image_uint8_512x512x3)
  wa = pipe.audio_features(pcm_16k)            # (1, T, 512)
  for frames, timing in pipe.stream(wa): ...   # frames: (k, 512, 512, 3) uint8; 50 primer frames, then 10 per block
"""
from __future__ import annotations

import gc
import pathlib
import time
from dataclasses import dataclass

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

from avatarforcing_tinygrad.audio import AudioEncoder, load_audio_encoder
from avatarforcing_tinygrad.flow import BLOCK, CLIP, FlowTransformer
from avatarforcing_tinygrad.motion import decoder_to_dtype, feats_to_nhwc, load_motion
from avatarforcing_tinygrad.sampler import FastSampler, Schedule
from avatarforcing_tinygrad.weights import load_flow, set_dtype


@dataclass
class BlockTiming:
  flow_ms: float
  decode_ms: float

  @property
  def total_ms(self) -> float: return self.flow_ms + self.decode_ms


class AvatarPipeline:
  def __init__(self, pretrained_dir: str | pathlib.Path, flow_dtype=dtypes.half, decoder_dtype=dtypes.half, nfe: int = 10):
    d = pathlib.Path(pretrained_dir)
    self.flow = FlowTransformer()
    rest = load_flow(self.flow, d / "flow_transformer.pth")
    set_dtype(self.flow, flow_dtype)
    self.audio = load_audio_encoder(d / "wav2vec2-base-960h", rest)
    self.enc, self.dec = load_motion(d / "motion_autoencoder.pth")
    if decoder_dtype != dtypes.float: decoder_to_dtype(self.dec, decoder_dtype)
    self.decoder_dtype = decoder_dtype
    self.sampler = FastSampler(self.flow, Schedule(nfe=nfe))   # AvatarVoice runs nfe=6 (4 denoising steps per block)
    self._decode_jit = TinyJit(self._decode)

  def set_reference(self, image: np.ndarray) -> None:
    """image: (512, 512, 3) uint8 RGB portrait. Encodes appearance + features once."""
    x = Tensor((image.astype(np.float32) / 255.0 * 2 - 1).transpose(2, 0, 1)[None].copy())
    s_r, feats = self.enc(x)
    s_r, r_s = s_r.realize(), self.dec.direction(self.enc.fc(s_r)).realize()   # r_s: the identity latent the flow is conditioned on
    feats = feats_to_nhwc(feats, BLOCK, self.decoder_dtype if self.decoder_dtype != dtypes.float else None)
    if getattr(self, "feats", None) is None: self.s_r, self.r_s, self.feats = s_r, r_s, feats
    else:  # a new portrait: write into the existing buffers, which the captured decode graph holds
      Tensor.realize(*(old.assign(new) for old, new in zip([self.s_r, self.r_s, *(t for t, _ in self.feats)], [s_r, r_s, *(t for t, _ in feats)])))

  def audio_features(self, pcm: np.ndarray, normalize: bool = True) -> Tensor:
    pcm, n = AudioEncoder.prepare(pcm, normalize=normalize)
    return self.audio(Tensor(pcm).unsqueeze(0), n).realize()

  def audio_features_bucketed(self, pcm: np.ndarray, normalize: bool = True, bucket_frames: int = 25) -> np.ndarray:
    """(n_frames, 512) features, identical to audio_features, from one captured graph per 1 s bucket (padded +
    masked; see Wav2Vec2.masked). For streaming phrases of arbitrary length without a compile per new length."""
    return self.audio.bucketed(pcm, normalize=normalize, bucket_frames=bucket_frames)

  def _decode(self, s: Tensor) -> Tensor:
    img = self.dec(s, self.feats)
    return ((img.float().clip(-1, 1) + 1) * 127.5).round().cast(dtypes.uint8).permute(0, 2, 3, 1).realize()

  def decode(self, latents: Tensor) -> np.ndarray:
    """latents (1, k <= 10, 512) -> (k, 512, 512, 3) uint8. Pads to the 10-frame graph."""
    k = latents.shape[1]
    if k < BLOCK: latents = latents.cat(latents[:, -1:].expand(1, BLOCK - k, 512), dim=1)
    s = (self.s_r.unsqueeze(1) + latents).reshape(BLOCK, 512).contiguous().realize()
    return self._decode_jit(s).numpy()[:k]

  def stream(self, wa: Tensor, noises: list[np.ndarray] | None = None, seed: int = 25):
    """Yields (frames uint8 (k, 512, 512, 3), BlockTiming): the 50-frame primer in 5 chunks, then 10 per block."""
    blocks = (wa.shape[1] - CLIP) // BLOCK
    if noises is None:
      r = np.random.default_rng(seed)
      noises = [r.standard_normal((1, CLIP, 512)).astype(np.float32)] + [r.standard_normal((1, BLOCK, 512)).astype(np.float32) for _ in range(blocks)]
    # Python's cyclic GC, walking tinygrad's object graph, stalls one block in ~20 by 100-500 ms: freeze what exists
    # and pause collection while streaming (refcounting still frees almost everything).
    gc_was_enabled = gc.isenabled(); gc.collect(); gc.freeze(); gc.disable()
    try:
      sync = Device[Device.DEFAULT].synchronize
      sync(); t0 = time.perf_counter()
      x = self.sampler.prime(wa[:, :CLIP], self.r_s, Tensor(noises[0])); x.realize(); sync()
      t_flow = (time.perf_counter() - t0) * 1000
      for i in range(0, CLIP, BLOCK):
        t0 = time.perf_counter(); f = self.decode(x[:, i:i + BLOCK]); t_dec = (time.perf_counter() - t0) * 1000
        yield f, BlockTiming(t_flow if i == 0 else 0.0, t_dec)
      for b in range(blocks):
        t = CLIP + BLOCK * b
        sync(); t0 = time.perf_counter()
        x = self.sampler.step(wa[:, t - 2:t + BLOCK], self.r_s, x, Tensor(noises[b + 1]), t - 2); x.realize(); sync()
        t_flow = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); f = self.decode(x[:, 2:]); t_dec = (time.perf_counter() - t0) * 1000
        yield f, BlockTiming(t_flow, t_dec)
    finally:
      gc.unfreeze()
      if gc_was_enabled: gc.enable()
