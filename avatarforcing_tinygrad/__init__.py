import os
import sys

# tinygrad master compiles its small host-side runtime helpers with LLVM by default on macOS (HCQ_RUNTIME_DEV=CPU:LLVM),
# which needs a separate LLVM install. The system clang works just as well. Must be set before tinygrad is imported.
if sys.platform == "darwin": os.environ.setdefault("HCQ_RUNTIME_DEV", "CPU:CLANG")
