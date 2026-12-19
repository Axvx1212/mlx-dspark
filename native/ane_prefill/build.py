#!/usr/bin/env python3
"""Build the zero-copy CoreML ANE dynamic FP16 matmul bridge (`libane_mm.dylib`)."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


def build() -> Path:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("ANE prefill bridge is only supported on Apple Silicon macOS.")
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    src = here / "ane_mm_bridge.mm"
    out = repo / "src" / "mlx_dspark" / "libane_mm.dylib"
    cmd = [
        "clang++", "-O3", "-shared", "-fPIC", "-fobjc-arc",
        "-framework", "Foundation", "-framework", "CoreML",
        str(src), "-o", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


if __name__ == "__main__":
    p = build()
    print(f"Built {p}", file=sys.stderr)
