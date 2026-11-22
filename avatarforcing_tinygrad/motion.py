"""AvatarForcing's motion autoencoder (LIA-style) in tinygrad: appearance/motion encoder + warping StyleGAN2 decoder.

Exact rewrites of the PyTorch code (the same ones the MLX port validated in decoder_fast_torch.py):
  * ModulatedConv2d as conv(x * style, W) * demod, one shared-weight conv instead of a grouped per-sample one
    (style scales input channels and demod scales output channels; both commute with the linear conv)
  * upfirdn2d as depthwise convs: blur = depthwise 4x4 conv, upsample = zero-insertion via a strided transposed conv
  * Direction's QR is of a *parameter*, so Q is computed once at load (numpy), and direction(a) = a @ Q.T
  * equalised-learning-rate scales (EqualConv2d / EqualLinear / ModulatedConv2d) are folded into the weights at load
  * grid_sample (bilinear, zeros padding, align_corners=False) built from four channels-last gathers. Channels-last
    makes each gathered pixel one contiguous run of C values: 14x faster than gathering from NCHW.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import torch_load

SQRT2 = math.sqrt(2)
from tinygrad.helpers import getenv  # noqa: E402
UPSAMPLE = getenv("AF_UPSAMPLE", "blurfirst")  # "blurfirst" (exact reordering, faster) or "transpose" (as the original)
CH = {4: 512, 8: 512, 16: 512, 32: 512, 64: 256, 128: 128, 256: 64, 512: 32}
BLUR = np.outer([1, 3, 3, 1], [1, 3, 3, 1]).astype(np.float32); BLUR /= BLUR.sum()


def lrelu(x: Tensor, bias: Tensor) -> Tensor: return (x + bias).leaky_relu(0.2) * SQRT2  # FusedLeakyReLU


def blur(x: Tensor, pad: tuple[int, int], gain: float = 1.0) -> Tensor:
  """upfirdn2d(x, kernel, up=1, down=1, pad=pad) as a depthwise 4x4 conv (the kernel is symmetric, so no flip)."""
  C = x.shape[1]
  k = Tensor(BLUR * gain, dtype=x.dtype).reshape(1, 1, 4, 4).expand(C, 1, 4, 4)
  return x.pad((pad[0], pad[1], pad[0], pad[1])).conv2d(k, groups=C)


def upsample2x(x: Tensor) -> Tensor:
  """upfirdn2d(x, kernel*4, up=2, pad=(2, 1)) (StyleGAN2's Upsample): zero-insertion + blur, done as a strided
  depthwise transposed conv with the 4x4 kernel. Output 2H x 2W."""
  C, H = x.shape[1], x.shape[2]
  k = Tensor(BLUR * 4, dtype=x.dtype).reshape(1, 1, 4, 4).expand(C, 1, 4, 4)
  y = x.conv_transpose2d(k, groups=C, stride=2)          # (H-1)*2 + 4 = 2H + 2
  return y[:, :, 1:1 + 2 * H, 1:1 + 2 * H]               # crop to match pad=(2,1): offset kh-1-p0 = 1


def grid_sample_nhwc(feat: Tensor, H: int, W: int, grid: Tensor) -> Tensor:
  """F.grid_sample(feat, grid, mode='bilinear', padding_mode='zeros', align_corners=False).
  feat: (B, H*W, C) channels-last; grid: (B, Ho, Wo, 2) in [-1, 1] (x, y). Returns (B, C, Ho, Wo)."""
  B, Ho, Wo, _ = grid.shape
  C = feat.shape[-1]
  ix = ((grid[..., 0] + 1) * W - 1) / 2
  iy = ((grid[..., 1] + 1) * H - 1) / 2
  x0, y0 = ix.floor(), iy.floor()
  out = None
  for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
    xc, yc = x0 + dx, y0 + dy
    w = (1 - (ix - xc).abs()) * (1 - (iy - yc).abs())
    valid = (xc >= 0) & (xc <= W - 1) & (yc >= 0) & (yc <= H - 1)
    idx = (yc.clip(0, H - 1) * W + xc.clip(0, W - 1)).cast(dtypes.int32).reshape(B, Ho * Wo, 1).expand(B, Ho * Wo, C)
    v = feat.gather(1, idx) * valid.where(w, 0).reshape(B, Ho * Wo, 1).cast(feat.dtype)
    out = v if out is None else out + v
  return out.reshape(B, Ho, Wo, C).permute(0, 3, 1, 2)


# ---------------------------------------------------------------- encoder

class Encoder:
  """EncoderApp (ConvLayer + 7 ResBlocks + 4x4 conv) and the motion MLP (fc). Weights folded, see `load`."""
  def __init__(self, sd: dict[str, Tensor]):
    self.sd = sd

  def __call__(self, x: Tensor) -> tuple[Tensor, list[Tensor]]:
    """x (B, 3, 512, 512) in [-1, 1] -> (s (B, 512), feats [8x8 ... 512x512])."""
    p = lambda k: self.sd["enc.net_app.convs." + k]
    res = [lrelu(x.conv2d(p("0.0.weight")), p("0.1.bias"))]
    h = res[0]
    for i in range(1, 8):
      a = lrelu(h.conv2d(p(f"{i}.conv1.0.weight"), padding=1), p(f"{i}.conv1.1.bias"))
      a = lrelu(blur(a, (2, 2)).conv2d(p(f"{i}.conv2.1.weight"), stride=2), p(f"{i}.conv2.2.bias"))
      skip = blur(h, (1, 1)).conv2d(p(f"{i}.skip.1.weight"), stride=2)
      h = (a + skip) / SQRT2
      res.append(h)
    s = h.conv2d(p("8.weight"))                                            # 4x4 -> 1x1
    res.append(s)
    return s.reshape(s.shape[0], -1), res[::-1][2:]

  def fc(self, s: Tensor) -> Tensor:
    for i in range(5): s = s.linear(self.sd[f"enc.fc.{i}.weight"].T, self.sd[f"enc.fc.{i}.bias"])
    return s


# ---------------------------------------------------------------- decoder

class Decoder:
  def __init__(self, sd: dict[str, Tensor], Q: Tensor):
    self.sd, self.Q = sd, Q

  def direction(self, alpha: Tensor) -> Tensor: return alpha @ self.Q.T

  def _modconv(self, x: Tensor, pre: str, style: Tensor, k: int, demod: bool = True, up: bool = False) -> Tensor:
    sd = self.sd
    W = sd[pre + ".weight"]                                                # (Cout, Cin, k, k), scale folded
    st = style.linear(sd[pre + ".modulation.weight"].T, sd[pre + ".modulation.bias"])  # (B, Cin)
    xs = x * st.reshape(*st.shape, 1, 1).cast(x.dtype)
    if up and UPSAMPLE == "blurfirst":
      # exact reordering: conv_transpose(stride 2) then blur == zero-insert ⊛ W ⊛ blur == (zero-insert ⊛ blur) ⊛ W,
      # i.e. StyleGAN2's Upsample followed by an ordinary stride-1 conv with the spatially flipped kernel. 4x the MACs,
      # but even-sized stride-1 3x3 convs (Winograd-eligible) instead of odd-sized (2H+1) transposed ones.
      C = xs.shape[1]
      bk = Tensor(BLUR * 4, dtype=xs.dtype).reshape(1, 1, 4, 4).expand(C, 1, 4, 4)
      out = xs.conv_transpose2d(bk, groups=C, stride=2).conv2d(W.flip((2, 3)))  # uncropped (2H+2) upsample, then valid conv -> 2H
    elif up: out = xs.conv_transpose2d(W.transpose(0, 1), stride=2)        # weight layout (Cin, Cout, k, k)
    else: out = xs.conv2d(W, padding=k // 2)
    if demod:
      d = (st.square() @ sd[pre + ".w2T"] + 1e-8).rsqrt()                 # (B, Cout), fp32; w2T precomputed at load
      out = out * d.reshape(*d.shape, 1, 1).cast(out.dtype)
    if up and UPSAMPLE != "blurfirst": out = blur(out, (1, 1), gain=4.0)
    return out

  def _styled(self, x, pre, style, up=False):
    return lrelu(self._modconv(x, pre + ".conv", style, 3, up=up), self.sd[pre + ".activate.bias"])  # noise is None

  def __call__(self, s: Tensor, feats_nhwc: list[tuple[Tensor, int]]) -> Tensor:
    """s (B, 512) appearance latent + motion; feats_nhwc: [(feat (B, HW, C), H)] for 8..512. -> image (B, 3, 512, 512)."""
    sd, B = self.sd, s.shape[0]
    out = self._styled(sd["dec.input.input"].expand(B, 512, 4, 4).cast(sd["dec.conv1.conv.weight"].dtype), "dec.conv1", s)
    skip_flow = skip = None
    for lvl, (feat, H) in enumerate(feats_nhwc):
      out = self._styled(out, f"dec.convs.{2 * lvl}", s, up=True)
      out = self._styled(out, f"dec.convs.{2 * lvl + 1}", s)
      # ToFlow: modulated 1x1 conv -> (2 flow channels, 1 mask channel), plus the upsampled coarser flow
      f = self._modconv(out, f"dec.to_flows.{lvl}.conv", s, 1, demod=False) + sd[f"dec.to_flows.{lvl}.bias"]
      if skip_flow is not None: f = f + upsample2x(skip_flow)
      xs = np.linspace(-1, 1, H, dtype=np.float64)
      base = Tensor(np.stack(np.meshgrid(xs, xs), 2).astype(np.float32))           # (H, W, 2), as the original builds it
      flow = f[:, 0:2].tanh().permute(0, 2, 3, 1).float() + base
      mask = f[:, 2:3].sigmoid()
      warp = grid_sample_nhwc(feat, H, H, flow).cast(out.dtype) * mask
      out = warp + out * (1 - mask)
      # ToRGB on the warped features: 1x1 conv + FusedLeakyReLU + bias, plus the upsampled coarser image
      rgb = lrelu(warp.conv2d(sd[f"dec.to_rgbs.{lvl}.conv.0.weight"]), sd[f"dec.to_rgbs.{lvl}.conv.1.bias"]) + sd[f"dec.to_rgbs.{lvl}.bias"]
      skip = rgb if skip is None else rgb + upsample2x(skip)
      skip_flow = f
    return skip


# ---------------------------------------------------------------- loading

def load_motion(path: str | pathlib.Path, device: str | None = None) -> tuple[Encoder, Decoder]:
  """motion_autoencoder.pth -> (Encoder, Decoder) with equalised-lr scales folded and Q precomputed."""
  from tinygrad import Device
  sd = torch_load(Tensor(pathlib.Path(path)))
  sd = {k[len("motion_autoencoder."):]: v.to(device or Device.DEFAULT) for k, v in sd.items() if not k.endswith(".kernel")}
  out = {}
  for k, v in sd.items():
    if k.endswith("weight") and v.ndim == 4:                               # EqualConv2d: w / sqrt(fan_in)
      out[k] = (v / math.sqrt(v.shape[1] * v.shape[2] * v.shape[3])).realize()
    elif k.endswith(".conv.weight") and v.ndim == 5:                        # ModulatedConv2d: (1, Cout, Cin, k, k)
      w = v[0]; out[k] = (w / math.sqrt(w.shape[1] * w.shape[2] * w.shape[3])).realize()
      out[k[:-len("weight")] + "w2T"] = out[k].square().sum(axis=(2, 3)).T.contiguous().realize()  # demod: constant
    elif k.endswith("modulation.weight") or (k.startswith("enc.fc.") and k.endswith("weight")):   # EqualLinear
      out[k] = (v / math.sqrt(v.shape[1])).realize()
    else: out[k] = v.realize()
  w = sd["dec.direction.weight"].numpy().astype(np.float64) + 1e-8
  Q, _ = np.linalg.qr(w)                                                   # (512, 20); torch.linalg.qr, same sign convention
  return Encoder(out), Decoder(out, Tensor(Q.astype(np.float32)).realize())


def decoder_to_dtype(dec: Decoder, dtype) -> None:
  """Cast the decoder's conv weights and biases (the 512x512 image path) to `dtype`. The style path stays fp32:
  modulation linears, demod sums, the direction Q and the constant input (tiny, and they set the scales)."""
  for k, v in list(dec.sd.items()):
    if k.startswith("dec.") and "modulation" not in k and not k.endswith("w2T") and "direction" not in k and k != "dec.input.input":
      dec.sd[k] = v.cast(dtype).realize()


def feats_to_nhwc(feats: list[Tensor], batch: int, dtype=None) -> list[tuple[Tensor, int]]:
  """Encoder features (1, C, H, W) -> channels-last (batch, H*W, C), once per portrait."""
  cast = (lambda t: t.cast(dtype)) if dtype is not None else (lambda t: t)
  return [(cast(f.permute(0, 2, 3, 1).reshape(1, -1, f.shape[1]).expand(batch, f.shape[2] * f.shape[3], f.shape[1])).contiguous().realize(), f.shape[2])
          for f in feats]
