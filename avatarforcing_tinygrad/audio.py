"""AvatarForcing's audio encoder in tinygrad: wav2vec2-base-960h + AvatarForcing's frame-rate interpolation and
audio projection (Linear 9216->512, LayerNorm, SiLU).

Matches `models/wav2vec2.py:Wav2VecModel` + `AvatarForcing.AudioEncoder.inference`:
  conv features (50 Hz) -> linear interpolation (align_corners=True) to the video frame count -> feature projection
  -> 12 post-LN transformer layers; all 12 layer outputs are concatenated per frame (layer-major) -> projection.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
from tinygrad import Tensor, nn
from tinygrad.nn.state import load_state_dict, safe_load

SAMPLE_RATE, FPS = 16000, 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # 640


def gelu(x: Tensor) -> Tensor: return 0.5 * x * (1 + (x / math.sqrt(2)).erf())  # exact (erf) GELU, wav2vec2's "gelu"


def interpolate_frames(x: Tensor, n: int) -> Tensor:
  """F.interpolate(x.transpose(1, 2), size=n, mode='linear', align_corners=True) on (B, T, C) -> (B, n, C)."""
  T = x.shape[1]
  pos = np.arange(n, dtype=np.float64) * ((T - 1) / (n - 1) if n > 1 else 0.0)
  lo = np.minimum(np.floor(pos).astype(np.int32), T - 1); hi = np.minimum(lo + 1, T - 1)
  w = Tensor((pos - lo).astype(np.float32)).reshape(1, n, 1)
  return x[:, Tensor(lo)] * (1 - w) + x[:, Tensor(hi)] * w


class ConvLayer:
  def __init__(self, cin: int, cout: int, k: int, stride: int, norm: bool):
    self.conv = nn.Conv1d(cin, cout, k, stride=stride, bias=False)
    if norm: self.layer_norm = nn.GroupNorm(cout, cout)  # wav2vec2 "group" norm: one group per channel (layer 0 only)

  def __call__(self, x: Tensor) -> Tensor:
    x = self.conv(x)
    if hasattr(self, "layer_norm"): x = self.layer_norm(x)
    return gelu(x)


class Attention:
  def __init__(self, d: int = 768, heads: int = 12):
    self.heads = heads
    self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

  def __call__(self, x: Tensor, key_mask: Tensor | None = None) -> Tensor:
    B, T, D = x.shape
    sh = lambda t: t.reshape(B, T, self.heads, D // self.heads).transpose(1, 2)
    o = sh(self.q_proj(x)).scaled_dot_product_attention(sh(self.k_proj(x)), sh(self.v_proj(x)), attn_mask=key_mask)
    return self.out_proj(o.transpose(1, 2).reshape(B, T, D))


class FeedForward:
  def __init__(self): self.intermediate_dense, self.output_dense = nn.Linear(768, 3072), nn.Linear(3072, 768)
  def __call__(self, x: Tensor) -> Tensor: return self.output_dense(gelu(self.intermediate_dense(x)))


class EncoderLayer:
  """Post-LN: x = LN(x + attn(x)); x = LN(x + ff(x))."""
  def __init__(self):
    self.attention, self.layer_norm = Attention(), nn.LayerNorm(768)
    self.feed_forward, self.final_layer_norm = FeedForward(), nn.LayerNorm(768)

  def __call__(self, x: Tensor, key_mask: Tensor | None = None) -> Tensor:
    x = self.layer_norm(x + self.attention(x, key_mask))
    return self.final_layer_norm(x + self.feed_forward(x))


class PosConv:
  """Grouped conv positional embedding (k=128, 16 groups). Weight-norm is folded into `weight` at load time."""
  def __init__(self): self.conv = nn.Conv1d(768, 768, 128, padding=64, groups=16)
  def __call__(self, x: Tensor) -> Tensor: return gelu(self.conv(x)[:, :, :-1])  # even kernel: drop the last step (SamePad)


class Wav2Vec2:
  def __init__(self):
    convs = [(1, 10, 5, True)] + [(512, 3, 2, False)] * 4 + [(512, 2, 2, False)] * 2
    self.feature_extractor = {"conv_layers": [ConvLayer(cin, 512, k, s, n) for cin, k, s, n in convs]}
    self.feature_projection = {"layer_norm": nn.LayerNorm(512), "projection": nn.Linear(512, 768)}
    self.encoder = {"pos_conv_embed": PosConv(), "layer_norm": nn.LayerNorm(768), "layers": [EncoderLayer() for _ in range(12)]}

  def __call__(self, audio: Tensor, n_frames: int) -> list[Tensor]:
    """audio (B, L) -> the 12 layer outputs, each (B, n_frames, 768)."""
    x = audio.unsqueeze(1)
    for layer in self.feature_extractor["conv_layers"]: x = layer(x)
    x = interpolate_frames(x.transpose(1, 2), n_frames)                              # 50 Hz -> 25 fps
    fp = self.feature_projection
    x = fp["projection"](fp["layer_norm"](x))
    enc = self.encoder
    x = enc["layer_norm"](x + enc["pos_conv_embed"](x.transpose(1, 2)).transpose(1, 2))
    outs = []
    for layer in enc["layers"]:
      x = layer(x)
      outs.append(x)
    return outs


  def masked(self, audio: Tensor, m0: Tensor, interp: Tensor, mn: Tensor) -> list[Tensor]:
    """The same network on audio padded to a fixed bucket, exactly equal to running it on the valid prefix:
    m0 (T0,) marks conv0's valid outputs (its GroupNorm statistics are taken over those only; the unpadded convs
    leave the valid prefix untouched); interp (N, T50) resamples the valid 50 Hz frames to the n video frames (zero
    rows beyond n); mn (N,) marks those n frames, zeroed before the positional conv (which then sees the same zero
    padding as the exact run) and masked out of attention. One graph per bucket instead of one compile per length."""
    x = audio.unsqueeze(1)
    c0 = self.feature_extractor["conv_layers"][0]
    x = c0.conv(x)
    m = m0.reshape(1, 1, -1); cnt = m.sum()
    mean = (x * m).sum(-1, keepdim=True) / cnt
    var = (((x - mean) * m) ** 2).sum(-1, keepdim=True) / cnt
    gn = c0.layer_norm
    x = gelu((x - mean) * (var + gn.eps).rsqrt() * gn.weight.reshape(1, -1, 1) + gn.bias.reshape(1, -1, 1))
    for layer in self.feature_extractor["conv_layers"][1:]: x = layer(x)
    x = interp.unsqueeze(0) @ x.transpose(1, 2)                                     # (1, N, 512)
    fp = self.feature_projection
    mask = mn.reshape(1, -1, 1)
    x = fp["projection"](fp["layer_norm"](x)) * mask
    enc = self.encoder
    x = enc["layer_norm"](x + enc["pos_conv_embed"](x.transpose(1, 2)).transpose(1, 2))
    key_mask = (mn > 0.5).reshape(1, 1, 1, -1)
    outs = []
    for layer in enc["layers"]:
      x = layer(x, key_mask)
      outs.append(x)
    return outs


def bucket_inputs(n_samples: int, n_frames: int, bucket_frames: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
  """Host-side masks for Wav2Vec2.masked: valid conv0 outputs, the align_corners interpolation matrix, frame mask."""
  N = -(-n_frames // bucket_frames) * bucket_frames
  Lb = N * SAMPLES_PER_FRAME
  conv_len = lambda L: [L := (L - k) // s + 1 for k, s in [(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2]
  T0b, T50b, T0, T50 = conv_len(Lb)[0], conv_len(Lb)[-1], conv_len(n_samples)[0], conv_len(n_samples)[-1]
  m0 = (np.arange(T0b) < T0).astype(np.float32)
  pos = np.arange(n_frames, dtype=np.float64) * ((T50 - 1) / (n_frames - 1) if n_frames > 1 else 0.0)
  lo = np.minimum(np.floor(pos).astype(np.int64), T50 - 1); hi = np.minimum(lo + 1, T50 - 1); w = pos - lo
  interp = np.zeros((N, T50b), np.float32)
  interp[np.arange(n_frames), lo] += (1 - w); interp[np.arange(n_frames), hi] += w
  mn = (np.arange(N) < n_frames).astype(np.float32)
  return Lb, m0, interp, mn


class AudioEncoder:
  """wav2vec2 + AvatarForcing's audio projection: 16 kHz PCM -> (1, n_frames, 512) audio features."""
  def __init__(self):
    self.wav2vec2 = Wav2Vec2()
    self.audio_projection = {0: nn.Linear(12 * 768, 512), 1: nn.LayerNorm(512)}

  @staticmethod
  def prepare(pcm: np.ndarray, n_frames: int | None = None, normalize: bool = True) -> tuple[np.ndarray, int]:
    """Wav2Vec2FeatureExtractor normalisation (optional) and AudioEncoder.inference's replicate padding."""
    pcm = np.asarray(pcm, dtype=np.float32)
    if n_frames is None: n_frames = int(np.ceil(len(pcm) * FPS / SAMPLE_RATE))
    if normalize: pcm = ((pcm - pcm.mean()) / np.sqrt(pcm.var() + 1e-7)).astype(np.float32)
    need = n_frames * SAMPLES_PER_FRAME
    if len(pcm) % need != 0 and len(pcm) < need: pcm = np.concatenate([pcm, np.full(need - len(pcm), pcm[-1], np.float32)])
    return pcm, n_frames

  def __call__(self, audio: Tensor, n_frames: int) -> Tensor:
    h = Tensor.stack(*self.wav2vec2(audio, n_frames), dim=2)            # (B, T, 12, 768): layer-major per frame
    p = self.audio_projection
    return p[1](p[0](h.reshape(h.shape[0], n_frames, -1))).silu()

  def _bucketed(self, audio: Tensor, m0: Tensor, interp: Tensor, mn: Tensor) -> Tensor:
    h = Tensor.stack(*self.wav2vec2.masked(audio, m0, interp, mn), dim=2)
    p = self.audio_projection
    return p[1](p[0](h.reshape(1, interp.shape[0], -1))).silu().realize()

  def bucketed(self, pcm: np.ndarray, normalize: bool = True, bucket_frames: int = 25) -> np.ndarray:
    """(n_frames, 512) features, identical to __call__ on the exact length, computed in a captured graph per bucket
    of `bucket_frames` video frames (25 = 1 s). The padding is never seen by the valid frames."""
    from tinygrad import TinyJit
    pcm, n = AudioEncoder.prepare(pcm, normalize=normalize)
    pcm = pcm[:n * SAMPLES_PER_FRAME]
    Lb, m0, interp, mn = bucket_inputs(len(pcm), n, bucket_frames)
    if not hasattr(self, "_jits"): self._jits = {}
    if Lb not in self._jits: self._jits[Lb] = TinyJit(self._bucketed)
    x = np.zeros(Lb, np.float32); x[:len(pcm)] = pcm
    out = self._jits[Lb](*(Tensor(a).realize() for a in (x[None], m0, interp, mn)))
    return out.numpy()[0, :n]


def load_audio_encoder(wav2vec_dir: str | pathlib.Path, flow_pth_rest: dict[str, Tensor]) -> AudioEncoder:
  """wav2vec_dir: the HF wav2vec2-base-960h folder; flow_pth_rest: non-flow tensors of flow_transformer.pth
  (returned by weights.load_flow), which hold audio_encoder.audio_projection.*."""
  enc = AudioEncoder()
  sd = safe_load(pathlib.Path(wav2vec_dir) / "model.safetensors")
  sd = {k[len("wav2vec2."):]: v for k, v in sd.items() if k.startswith("wav2vec2.") and "masked_spec_embed" not in k}
  from tinygrad import Device
  # move off the DISK device first: arithmetic on lazy views into the safetensors file isn't supported
  g, v = (sd.pop(f"encoder.pos_conv_embed.conv.weight_{x}").to(Device.DEFAULT) for x in ("g", "v"))
  # weight_norm(dim=2): w[:, :, k] = g[k] * v[:, :, k] / ||v[:, :, k]||
  sd["encoder.pos_conv_embed.conv.weight"] = (g * v / (v.float().square().sum(axis=(0, 1), keepdim=True).sqrt())).contiguous()
  load_state_dict(enc.wav2vec2, sd, strict=True, verbose=False)
  proj = {k[len("audio_encoder.audio_projection."):]: v for k, v in flow_pth_rest.items() if k.startswith("audio_encoder.audio_projection.")}
  load_state_dict(enc.audio_projection, proj, strict=True, verbose=False)
  return enc
