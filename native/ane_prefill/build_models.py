#!/usr/bin/env python3
"""Compile weightless iOS18 FP16 CoreML MIL bundles for ANE+GPU hybrid prefill.

Usage:
    uv run --offline --no-project --python 3.12 --with coremltools -- \
        python native/ane_prefill/build_models.py

Generates into ``src/mlx_dspark/data/ane_models/``:
  * ``mm_{M}_{K}_{N}.mlmodelc`` — dynamic FP16 matmul ``a[1,M,K] @ b[1,N,K]^T``
    (K > 8192 is split into 4096-wide tiles inside MIL so CoreML stays on ANE.)
  * ``mlp_{M}_4096_12288.mlmodelc`` — fused tiled SwiGLU MLP
    ``sum_t (silu(x @ wg_t^T) * (x @ wu_t^T)) @ wd_t^T`` with 2048-wide intermediate
    tiles (6 tiles), keeping intermediates in ANE SRAM (~7.2 TF on M4). SiLU is spelled
    with ``tanh``, see ``_silu``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "src" / "mlx_dspark" / "data" / "ane_models"

# Row buckets covering full chunks (2048..4096) and partial tail chunks cleanly.
# Omit mlp_1536 and mlp_3584 which measured tiling cliffs on M4 ANE.
DEFAULT_MM_M = (512, 768, 1024, 1280, 1408, 1536, 1792, 2048, 2560, 3072, 3200, 3584, 4096)
DEFAULT_MM_KN = (
    (4096, 12288),
    (12288, 4096),
    (4096, 8192),
    (4096, 4096),
)
DEFAULT_MLP_M = (512, 768, 1024, 1280, 1408, 1792, 2048, 2560, 3072, 3200, 4096)
MLP_H = 4096
MLP_I = 12288
MLP_TILE = 2048
SDPA_NQ = 8
SDPA_NKV = 2
SDPA_Q = 512
SDPA_D = 256
DEFAULT_SDPA_KV = (4096, 5120, 6144, 7168, 8192)


def _compile(prog, name: str, tmp: Path, dst: Path) -> None:
    ml = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    pkg = tmp / f"{name}.mlpackage"
    ml.save(str(pkg))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(tmp)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    built = tmp / f"{name}.mlmodelc"
    target = dst / f"{name}.mlmodelc"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(built, target)


def build_mm(m: int, k: int, n: int, tmp: Path, dst: Path) -> None:
    name = f"mm_{m}_{k}_{n}"
    if k > 8192 and k % 4096 == 0:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, m, k), dtype=types.fp16),
                mb.TensorSpec(shape=(1, n, k), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog(a, b):
            acc = None
            for off in range(0, k, 4096):
                ak = mb.slice_by_size(x=a, begin=[0, 0, off], size=[1, m, 4096])
                bk = mb.slice_by_size(x=b, begin=[0, 0, off], size=[1, n, 4096])
                y = mb.matmul(x=ak, y=bk, transpose_x=False, transpose_y=True)
                acc = y if acc is None else mb.add(x=acc, y=y)
            return mb.identity(x=acc, name="out")
    else:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, m, k), dtype=types.fp16),
                mb.TensorSpec(shape=(1, n, k), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog(a, b):
            return mb.matmul(x=a, y=b, transpose_x=False, transpose_y=True, name="out")
    _compile(prog, name, tmp, dst)


def _silu(g):
    """``g * (0.5 * tanh(0.5 * g) + 0.5)``, which is SiLU exactly. Not ``mb.silu``: the ANE
    evaluates that (and ``g * sigmoid(g)``, to the same bits) from a coarse table, off by up to
    0.015 near ``g = +-0.5``. That was most of the ANE prefill's drift from float32: mean KL at
    12k tokens 0.0074, against 0.0032 like this and 0.0013 on the GPU (docs/ANE_PREFILL.md).
    tests/test_ane_prefill.py holds the compiled bundles to it."""
    half = np.float16(0.5)
    t = mb.tanh(x=mb.mul(x=g, y=half))
    return mb.mul(x=g, y=mb.add(x=mb.mul(x=t, y=half), y=half))


def build_mlp(m: int, h: int, inter: int, tile: int, tmp: Path, dst: Path) -> None:
    name = f"mlp_{m}_{h}_{inter}"

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, m, h), dtype=types.fp16),
            mb.TensorSpec(shape=(1, inter, h), dtype=types.fp16),
            mb.TensorSpec(shape=(1, inter, h), dtype=types.fp16),
            mb.TensorSpec(shape=(1, h, inter), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x, wg, wu, wd):
        acc = None
        for off in range(0, inter, tile):
            wgt = mb.slice_by_size(x=wg, begin=[0, off, 0], size=[1, tile, h])
            wut = mb.slice_by_size(x=wu, begin=[0, off, 0], size=[1, tile, h])
            wdt = mb.slice_by_size(x=wd, begin=[0, 0, off], size=[1, h, tile])
            g = mb.matmul(x=x, y=wgt, transpose_x=False, transpose_y=True)
            u = mb.matmul(x=x, y=wut, transpose_x=False, transpose_y=True)
            s = mb.mul(x=_silu(g), y=u)
            y = mb.matmul(x=s, y=wdt, transpose_x=False, transpose_y=True)
            acc = y if acc is None else mb.add(x=acc, y=y)
        return mb.identity(x=acc, name="out")

    _compile(prog, name, tmp, dst)


def build_sdpa(n_q: int, n_kv: int, q_len: int, kv_len: int, head_dim: int,
               tmp: Path, dst: Path) -> None:
    name = f"sdpa_{n_q}q{n_kv}kv_{q_len}_{kv_len}"
    rep = n_q // n_kv

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, n_q, q_len, head_dim), dtype=types.fp16),
            mb.TensorSpec(shape=(1, n_kv, kv_len, head_dim), dtype=types.fp16),
            mb.TensorSpec(shape=(1, n_kv, kv_len, head_dim), dtype=types.fp16),
            mb.TensorSpec(shape=(1, 1, q_len, kv_len), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(q, k, v, mask):
        k_exp = mb.reshape(
            x=mb.tile(x=mb.expand_dims(x=k, axes=[2]), reps=[1, 1, rep, 1, 1]),
            shape=[1, n_q, kv_len, head_dim],
        )
        v_exp = mb.reshape(
            x=mb.tile(x=mb.expand_dims(x=v, axes=[2]), reps=[1, 1, rep, 1, 1]),
            shape=[1, n_q, kv_len, head_dim],
        )
        return mb.scaled_dot_product_attention(
            query=q, key=k_exp, value=v_exp, attn_mask=mask, name="out"
        )

    _compile(prog, name, tmp, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--only", choices=("mm", "mlp", "sdpa"), help="build one bundle family")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ane-models-") as td:
        tmp = Path(td)
        for m in DEFAULT_MM_M if args.only in (None, "mm") else ():
            for k, n in DEFAULT_MM_KN:
                target = args.out_dir / f"mm_{m}_{k}_{n}.mlmodelc"
                if args.skip_existing and target.is_dir():
                    continue
                print(f"compiling mm_{m}_{k}_{n}...", flush=True)
                build_mm(m, k, n, tmp, args.out_dir)
        for m in DEFAULT_MLP_M if args.only in (None, "mlp") else ():
            target = args.out_dir / f"mlp_{m}_{MLP_H}_{MLP_I}.mlmodelc"
            if args.skip_existing and target.is_dir():
                continue
            print(f"compiling mlp_{m}_{MLP_H}_{MLP_I} (tile={MLP_TILE})...", flush=True)
            build_mlp(m, MLP_H, MLP_I, MLP_TILE, tmp, args.out_dir)
        for kv_len in DEFAULT_SDPA_KV if args.only in (None, "sdpa") else ():
            target = args.out_dir / f"sdpa_{SDPA_NQ}q{SDPA_NKV}kv_{SDPA_Q}_{kv_len}.mlmodelc"
            if args.skip_existing and target.is_dir():
                continue
            print(f"compiling sdpa_{SDPA_NQ}q{SDPA_NKV}kv_{SDPA_Q}_{kv_len}...", flush=True)
            build_sdpa(SDPA_NQ, SDPA_NKV, SDPA_Q, kv_len, SDPA_D, tmp, args.out_dir)
    print(f"Done -> {args.out_dir}")


if __name__ == "__main__":
    main()
