"""Load AvatarForcing checkpoints (torch .pth zips) with tinygrad: no torch needed."""
from __future__ import annotations

import pathlib

from tinygrad import Tensor
from tinygrad.nn.state import load_state_dict, torch_load

# the checkpoint's stored masks are the *inverse* of the masks the code builds, and inference never loads them
SKIP = ("flow_transformer.alignment_mask", "flow_transformer.block_bidir_causal_lookahead_mask")


def load_flow(model, path: str | pathlib.Path) -> dict[str, Tensor]:
  """Loads `flow_transformer.*` into `model`; returns the rest (e.g. audio_encoder.audio_projection.*)."""
  sd = torch_load(Tensor(pathlib.Path(path)))
  flow = {k[len("flow_transformer."):]: v for k, v in sd.items() if k.startswith("flow_transformer.") and k not in SKIP}
  load_state_dict(model, flow, strict=True, verbose=False)
  return {k: v for k, v in sd.items() if not k.startswith("flow_transformer.")}


def set_dtype(model, dtype):
  """Cast the flow transformer's weights. The tiny conditioning modules (t_embedder, c_embedder) stay fp32, like the
  MLX port: they run once per block on a few dozen tokens and feed everything else."""
  from tinygrad import dtypes
  from tinygrad.nn.state import get_state_dict
  if dtype == dtypes.float: return
  for k, v in get_state_dict(model).items():
    if not k.startswith(("t_embedder", "c_embedder")) and dtypes.is_float(v.dtype): v.replace(v.cast(dtype).realize())
