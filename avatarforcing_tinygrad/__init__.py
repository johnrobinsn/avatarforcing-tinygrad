import os
import sys

# tinygrad master compiles its small host-side runtime helpers with LLVM by default on macOS (HCQ_RUNTIME_DEV=CPU:LLVM),
# which needs a separate LLVM install. The system clang works just as well. Must be set before tinygrad is imported.
if sys.platform == "darwin": os.environ.setdefault("HCQ_RUNTIME_DEV", "CPU:CLANG")
# Winograd for 3x3 stride-1 convs: the motion decoder is mostly those (248 -> 217 ms per block on an M5; 162 ms with
# the blur-first upsampling). Must be set before tinygrad is imported.
os.environ.setdefault("WINO", "1")
