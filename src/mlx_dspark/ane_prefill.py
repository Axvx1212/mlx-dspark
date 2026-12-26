"""Apple Neural Engine (ANE) and Metal GPU hybrid prefill for affine quantized linears.

During wide prompt prefill (rows >= 512), the 16-core ANE executes dynamic FP16
``A @ B^T`` matrix multiplications and fused tiled SwiGLU MLPs through public
``CoreML.framework`` APIs and zero-copy ``MLMultiArray`` buffers over MLX unified memory.
The Metal GPU runs the remaining rows using native 4-bit/quantized matmul (avoiding
100 MB FP16 DRAM read contention), dequantizes upcoming weights with a fused ``uint4``
Metal kernel, and overlaps independent GDN/attention work (``in_proj_z``, ``q_proj``/KV).

Key behaviors:
  * Decode steps (rows < 512) bypass ANE and run on stock GPU kernels.
  * FP16's range is narrow at both ends, so inputs are moved to its middle by a power of two,
    which rounds nothing (``_pow2_scale``; the fused MLP does it with ``_MLP_DOWN_GAIN``).
    Without it the products of small activations and small weights underflow: that was most
    of the ANE's drift. An output that overflowed anyway is caught and redone on the GPU.
  * Fused SwiGLU MLP falls back to the scaled 3-call matmul path if max(|x|) > 80.
  * Shapes with K > 8192 (such as 12288 to 4096 down_proj) split K into 4096-wide
    tiles inside the compiled ``.mlmodelc`` graph so CoreML stays on ANE.
  * ``release_scratch`` frees all FP16 output scratch buffers when prefill ends,
    leaving zero steady-state RAM overhead during decoding.
  * Non-Apple-Silicon hosts, missing ``libane_mm.dylib``, unsupported shapes, or
    ``MLX_DSPARK_ANE_PREFILL=0`` fall back to normal GPU prefill.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ANE_PREFILL_ENABLED = os.environ.get("MLX_DSPARK_ANE_PREFILL", "1").strip().lower() not in (
    "0", "false", "off", "no",
)

# A linear projection's input is scaled so that its largest value lands in [64, 128). On
# Ornith-1.5-9B the largest row of weights sums to 604 in absolute value, so an output reaches
# FP16's 65504 only if every input sits at that peak with matching signs.
_PEAK_LOG2 = 7
_MLP_FP16_SAFE_MAX = 80.0
# The fused MLP is not linear in its input, but it is in `down_proj`, so the products that underflow
# there are lifted by scaling those weights and dividing the output. The largest output over 9,000
# tokens was 282, times 16 a fourteenth of what FP16 holds. Scaling `up_proj` would be as exact but
# not safe: the ANE clips an elementwise product at 65504 without a trace, whereas a matrix product
# that overflows can be seen (``_overflowed``).
_MLP_DOWN_GAIN = 16.0
# Bump when a change moves what this path computes. Prefixes saved to disk carry it, so one written
# by a less exact version is computed again instead of being reused for as long as it lives.
NUMERICS = 2
_DEFAULT_ANE_FRAC = 0.82
_MM_RE = re.compile(r"^mm_(\d+)_(\d+)_(\d+)\.mlmodelc$")
_MLP_RE = re.compile(r"^mlp_(\d+)_(\d+)_(\d+)\.mlmodelc$")
_SDPA_RE = re.compile(r"^sdpa_(\d+)q(\d+)kv_(\d+)_(\d+)\.mlmodelc$")

_DEQ4_FP16_SRC = """
    const uint kp = uint(w_shape[1]);
    const uint kp4 = kp >> 2;
    const uint n_groups = kp >> 3;
    const uint tx = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    if (tx >= kp4 || row >= uint(w_shape[0])) return;

    const uint4 w4 = reinterpret_cast<const device uint4*>(w)[size_t(row) * kp4 + tx];
    const size_t sb_idx = size_t(row) * n_groups + (tx >> 1);
    const float sc = float(s[sb_idx]);
    const float bi = float(b[sb_idx]);

    device half4* o4 = reinterpret_cast<device half4*>(out) + (size_t(row) * (kp * 2) + tx * 8);
    const uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
    for (int i = 0; i < 4; ++i) {
        const uint v = ws[i];
        o4[2 * i] = half4(
            half(float(v & 0xfu) * sc + bi),
            half(float((v >> 4) & 0xfu) * sc + bi),
            half(float((v >> 8) & 0xfu) * sc + bi),
            half(float((v >> 12) & 0xfu) * sc + bi));
        o4[2 * i + 1] = half4(
            half(float((v >> 16) & 0xfu) * sc + bi),
            half(float((v >> 20) & 0xfu) * sc + bi),
            half(float((v >> 24) & 0xfu) * sc + bi),
            half(float((v >> 28) & 0xfu) * sc + bi));
    }
"""

_DEQ4_KERNEL = None
_DEQ4_KERNEL_FAILED = False


def _get_deq4_kernel():
    global _DEQ4_KERNEL, _DEQ4_KERNEL_FAILED
    if _DEQ4_KERNEL is not None:
        return _DEQ4_KERNEL
    if _DEQ4_KERNEL_FAILED:
        return None
    try:
        _DEQ4_KERNEL = mx.fast.metal_kernel(
            name="dspark_fast_deq4_fp16",
            input_names=["w", "s", "b"],
            output_names=["out"],
            source=_DEQ4_FP16_SRC,
        )
    except Exception:  # noqa: BLE001 — fall back to mx.dequantize
        _DEQ4_KERNEL_FAILED = True
        return None
    return _DEQ4_KERNEL


def fast_deq4_fp16(w: mx.array, s: mx.array, b: mx.array) -> mx.array:
    """Dequantize affine 4-bit ``group_size=64`` weights directly to FP16 via Metal."""
    n = int(w.shape[0])
    kp = int(w.shape[1])
    kp4 = kp >> 2
    tg = 256 if (kp4 % 256 == 0) else (128 if (kp4 % 128 == 0) else (64 if (kp4 % 64 == 0) else min(32, kp4)))
    kern = _get_deq4_kernel()
    if kern is None:
        return mx.dequantize(w, s, b, group_size=64, bits=4, dtype=mx.float16)
    return kern(
        inputs=[w, s, b],
        template=[("T", s.dtype)],
        grid=(kp4, n, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, kp * 8)],
        output_dtypes=[mx.float16],
    )[0]


def _can_fast_deq4(mod) -> bool:
    w = mod["weight"]
    s = mod["scales"]
    b = mod["biases"]
    return (
        int(mod.bits) == 4
        and int(mod.group_size) == 64
        and getattr(mod, "mode", "affine") == "affine"
        and w.dtype == mx.uint32
        and w.ndim == 2
        and int(w.shape[1]) > 0
        and int(w.shape[1]) % 8 == 0
        and s.dtype == b.dtype
        and s.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    )


def _deq_fp16(mod, gain: float = 1.0) -> mx.array:
    """``mod``'s weights in FP16, times ``gain`` (a power of two)."""
    scales, biases = mod["scales"], mod["biases"]
    if gain != 1.0:
        scales, biases = scales * gain, biases * gain
    if _can_fast_deq4(mod):
        return fast_deq4_fp16(mod["weight"], scales, biases)
    return mx.dequantize(
        mod["weight"], scales, biases,
        group_size=mod.group_size, bits=mod.bits, dtype=mx.float16,
    )


def _pow2_scale(x: mx.array) -> tuple[mx.array, mx.array]:
    """``(s, 1/s)`` in ``x``'s dtype, with ``s`` the power of two that brings ``max(|x|)`` into
    ``[2**(_PEAK_LOG2 - 1), 2**_PEAK_LOG2)``.

    A power of two only moves the exponent, so ``x * s`` and the way back are exact. Dividing by
    ``max(|x|) / 32``, as this did, rounded every value of a BF16 input and output once more.
    Built from the exponent bits because ``mx.power`` need not return an exact power. ``s`` stays
    within ``[2**-14, 2**15]``, which FP16 holds too."""
    peak = mx.max(mx.abs(x)).astype(mx.float32).reshape(1)
    exponent = mx.bitwise_and(mx.right_shift(peak.view(mx.int32), 23), 255)
    e = mx.clip(253 + _PEAK_LOG2 - exponent, 127 - 14, 127 + 15)      # biased exponent of s
    return (mx.left_shift(e, 23).view(mx.float32).astype(x.dtype),
            mx.left_shift(254 - e, 23).view(mx.float32).astype(x.dtype))


def _overflowed(buf: mx.array) -> bool:
    """Whether a matrix product the ANE wrote to ``buf`` (``[rows, n]``, FP16) went past 65504.

    It shows in one of two ways. Entries that overflow, if only in a partial sum, are inf, and the
    others stay exact; far past the limit a row's infs cancel and the ANE writes the whole row as
    zeros. The first is two integer maxima over the raw bits (positive inf and NaN start at 0x7C00,
    negative ones at 0xFC00), the second a look at every 64th column. Reading 16 MB costs a core
    2 ms while the GPU is busy, 3% of a prefill if done for every product: hence
    :func:`_cannot_overflow`."""
    raw = memoryview(buf)
    bits = np.frombuffer(raw, np.uint16)
    if int(bits.max()) >= 0xFC00 or int(np.frombuffer(raw, np.int16).max()) >= 0x7C00:
        return True
    return bool(((bits.reshape(buf.shape[0], -1)[:, ::64] & 0x7FFF) == 0).all(axis=1).any())


def _cannot_overflow(mod: nn.QuantizedLinear) -> bool:
    """Whether no input that :func:`_pow2_scale` lets through can overflow ``mod``'s product.

    By Cauchy-Schwarz every partial sum, in any order, is at most the norm of the input row times
    the norm of the weight row; the scaled input's is below ``2**_PEAK_LOG2 * sqrt(in_k)``. The
    weights' is first bounded from the scales alone, and computed only if that isn't enough."""
    bits, group = int(mod.bits), int(mod.group_size)
    in_k, _ = _shape_kn(mod)
    limit = 60000.0 / (2.0**_PEAK_LOG2 * in_k**0.5)
    s, b = mod["scales"].astype(mx.float32), mod["biases"].astype(mx.float32)
    largest = mx.maximum(mx.abs(b), mx.abs(b + (2**bits - 1) * s))
    if float(mx.sqrt(mx.max(mx.sum(group * mx.square(largest), axis=-1))).item()) <= limit:
        return True
    w = mx.dequantize(mod["weight"], s, b, group_size=group, bits=bits)
    return float(mx.sqrt(mx.max(mx.sum(mx.square(w), axis=-1))).item()) <= limit


def _qmm(mod: nn.QuantizedLinear, x: mx.array) -> mx.array:
    """Direct quantized matmul bypassing ``nn.QuantizedLinear.__call__`` hooks."""
    return mx.quantized_matmul(
        x, mod["weight"], scales=mod["scales"], biases=mod["biases"],
        transpose=True, group_size=mod.group_size, bits=mod.bits,
    )


def _swiglu(a: mx.array, b: mx.array) -> mx.array:
    try:
        from mlx_lm.models.activations import swiglu
        return swiglu(a, b)
    except Exception:  # noqa: BLE001
        return nn.silu(a) * b


def _ptr_of(arr: mx.array) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(memoryview(arr)))


def _eligible_module(mod) -> bool:
    return (
        isinstance(mod, nn.QuantizedLinear)
        and getattr(mod, "mode", "affine") == "affine"
        and mod.get("biases") is not None
    )


def _shape_kn(mod) -> tuple[int, int]:
    out_n = int(mod["weight"].shape[0])
    in_k = int(mod["weight"].shape[1]) * 32 // int(mod.bits)
    return in_k, out_n


def _flatten_arrays(obj, out: list[mx.array]) -> None:
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _flatten_arrays(item, out)


def _default_preferred_chunk(total_bytes: int | None = None) -> int:
    """Default ANE prefill chunk size: cap to 2048 on <=24 GB Macs to halve transient RAM
    and run memory-guard / cache-clear checks twice as often."""
    raw = os.environ.get("MLX_DSPARK_ANE_PREFILL_CHUNK", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    if total_bytes is None:
        try:
            from .roofline import system_memory

            total_bytes = int(system_memory().get("total_bytes") or 0)
        except Exception:  # noqa: BLE001 — fallback safely
            total_bytes = 0
    if total_bytes and total_bytes <= 24 * (1024 ** 3):
        return 2048
    return 4096


class ANEPrefillEngine:
    """Zero-copy CoreML ANE + Metal GPU hybrid co-prefill runner."""

    def __init__(self, lib_path: Path, models_dir: Path):
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.ane_load_model.argtypes = [ctypes.c_char_p]
        self._lib.ane_load_model.restype = ctypes.c_void_p
        self._lib.ane_free_model.argtypes = [ctypes.c_void_p]
        self._lib.ane_matmul_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        self._lib.ane_matmul_fp16.restype = ctypes.c_int
        self._has_mlp_fn = hasattr(self._lib, "ane_mlp_fp16")
        if self._has_mlp_fn:
            self._lib.ane_mlp_fp16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self._lib.ane_mlp_fp16.restype = ctypes.c_int
        self._has_sdpa_fn = hasattr(self._lib, "ane_sdpa_fp16")
        if self._has_sdpa_fn:
            self._lib.ane_sdpa_fp16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
            ]
            self._lib.ane_sdpa_fp16.restype = ctypes.c_int

        self._model_paths: dict[tuple[int, int, int], bytes] = {}
        self._mlp_paths: dict[tuple[int, int, int], bytes] = {}
        self._sdpa_paths: dict[tuple[int, int, int, int], bytes] = {}
        self._handles: dict[tuple[int, int, int], int] = {}
        self._mlp_handles: dict[tuple[int, int, int], int] = {}
        self._sdpa_handles: dict[tuple[int, int, int, int], int] = {}
        self._failed_shapes: set[tuple[int, int, int]] = set()
        self._failed_mlp_shapes: set[tuple[int, int, int]] = set()
        self._failed_sdpa_shapes: set[tuple[int, int, int, int]] = set()

        for entry in sorted(models_dir.iterdir()):
            if not entry.is_dir():
                continue
            m = _MM_RE.match(entry.name)
            if m:
                key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                self._model_paths[key] = str(entry).encode("utf-8")
                continue
            if self._has_mlp_fn:
                m = _MLP_RE.match(entry.name)
                if m:
                    key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    self._mlp_paths[key] = str(entry).encode("utf-8")
                    continue
            if self._has_sdpa_fn:
                m = _SDPA_RE.match(entry.name)
                if m:
                    key = (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
                    self._sdpa_paths[key] = str(entry).encode("utf-8")

        self._kn_supported: frozenset[tuple[int, int]] = frozenset(
            (k, n) for (_, k, n) in self._model_paths
        )
        self._mlp_hi_supported: frozenset[tuple[int, int]] = frozenset(
            (h, inter) for (_, h, inter) in self._mlp_paths
        )
        self._next_mod: dict[int, nn.QuantizedLinear] = {}
        self._next_prefetch: dict[int, tuple[nn.QuantizedLinear, ...]] = {}
        self._down_gain: dict[int, float] = {}       # id(down_proj of a fused MLP) -> weight gain
        self._unchecked: set[int] = set()            # id(mod) of linears that _cannot_overflow
        self._prefetched: dict[int, tuple[mx.array, float]] = {}      # id(mod) -> (weights, gain)
        self._out_bufs: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        self._out_idx: dict[tuple[int, int], int] = {}
        self._sdpa_out_bufs: dict[int, tuple[mx.array, mx.array]] = {}
        self._sdpa_out_idx: dict[int, int] = {}
        self._sdpa_kv_bufs: dict[int, tuple[mx.array, mx.array]] = {}
        self._pending_out: dict[tuple, mx.array] = {}
        # (id(x), x_ref, x16_buf, cached_m, 1 / scale)
        self._last_inp_cache: tuple[int, mx.array, mx.array, int, mx.array] | None = None
        # Optional tuned prefill chunk size (2048 on <=24 GB Macs, 4096 above).
        self.preferred_chunk: int = _default_preferred_chunk()
        # Set by :meth:`suspend` (the memory guard's CRITICAL shed); cleared only by
        # :meth:`prepare_for_model`, i.e. the next model load. While set, :meth:`matmul`
        # and :meth:`mlp` fall back to the GPU and no CoreML model is (re)loaded.
        self.suspended = False

    @property
    def loaded_shapes(self) -> int:
        return len(self._model_paths) + len(self._mlp_paths) + len(self._sdpa_paths)

    @property
    def active_handles(self) -> int:
        return len(self._handles) + len(self._mlp_handles) + len(self._sdpa_handles)

    def _has_shape(self, m_ane: int, in_k: int, out_n: int) -> bool:
        key = (m_ane, in_k, out_n)
        return key in self._model_paths and key not in self._failed_shapes

    def _has_mlp_shape(self, m_ane: int, h: int, inter: int) -> bool:
        key = (m_ane, h, inter)
        return key in self._mlp_paths and key not in self._failed_mlp_shapes

    def _get_handle(self, m_ane: int, in_k: int, out_n: int) -> int | None:
        if self.suspended:
            return None
        key = (m_ane, in_k, out_n)
        h = self._handles.get(key)
        if h:
            return h
        path = self._model_paths.get(key)
        if path is None or key in self._failed_shapes:
            return None
        h = self._lib.ane_load_model(path)
        if not h:
            self._failed_shapes.add(key)
            return None
        self._handles[key] = h
        return h

    def _get_mlp_handle(self, m_ane: int, h_dim: int, inter: int) -> int | None:
        if self.suspended or not self._has_mlp_fn:
            return None
        key = (m_ane, h_dim, inter)
        h = self._mlp_handles.get(key)
        if h:
            return h
        path = self._mlp_paths.get(key)
        if path is None or key in self._failed_mlp_shapes:
            return None
        h = self._lib.ane_load_model(path)
        if not h:
            self._failed_mlp_shapes.add(key)
            return None
        self._mlp_handles[key] = h
        return h

    def _get_sdpa_handle(self, n_q: int, n_kv: int, q_len: int, kv_len: int) -> int | None:
        if self.suspended or not self._has_sdpa_fn:
            return None
        key = (n_q, n_kv, q_len, kv_len)
        h = self._sdpa_handles.get(key)
        if h:
            return h
        path = self._sdpa_paths.get(key)
        if path is None or key in self._failed_sdpa_shapes:
            return None
        h = self._lib.ane_load_model(path)
        if not h:
            self._failed_sdpa_shapes.add(key)
            return None
        self._sdpa_handles[key] = h
        return h

    def _get_sdpa_out_buf(self, n_blocks: int) -> tuple[tuple[str, int, int], mx.array]:
        slots = self._sdpa_out_bufs.get(n_blocks)
        if slots is None:
            b0 = mx.zeros((n_blocks, 8, 512, 256), dtype=mx.float16)
            b1 = mx.zeros((n_blocks, 8, 512, 256), dtype=mx.float16)
            mx.eval(b0, b1)
            slots = (b0, b1)
            self._sdpa_out_bufs[n_blocks] = slots
        idx = self._sdpa_out_idx.get(n_blocks, 0)
        self._sdpa_out_idx[n_blocks] = idx ^ 1
        slot_key = ("sdpa", n_blocks, idx)
        prev_y = self._pending_out.pop(slot_key, None)
        if prev_y is not None:
            mx.eval(prev_y)
        return slot_key, slots[idx]

    def _get_sdpa_kv_bufs(self, kv_b: int) -> tuple[mx.array, mx.array]:
        pair = self._sdpa_kv_bufs.get(kv_b)
        if pair is None:
            k_buf = mx.zeros((2, kv_b, 256), dtype=mx.float16)
            v_buf = mx.zeros((2, kv_b, 256), dtype=mx.float16)
            mx.eval(k_buf, v_buf)
            pair = (k_buf, v_buf)
            self._sdpa_kv_bufs[kv_b] = pair
        return pair

    def _eligible_mlp(self, mlp_mod) -> tuple[int, int] | None:
        if not self._has_mlp_fn or mlp_mod is None:
            return None
        g = getattr(mlp_mod, "gate_proj", None)
        u = getattr(mlp_mod, "up_proj", None)
        d = getattr(mlp_mod, "down_proj", None)
        if g is None or u is None or d is None:
            return None
        if not (_eligible_module(g) and _eligible_module(u) and _eligible_module(d)):
            return None
        if "bias" in g or "bias" in u or "bias" in d:
            return None
        hg, ig = _shape_kn(g)
        hu, iu = _shape_kn(u)
        id_, hd = _shape_kn(d)
        if hg != hu or ig != iu or id_ != ig or hd != hg:
            return None
        if (hg, ig) not in self._mlp_hi_supported:
            return None
        return hg, ig

    def supports_model(self, model) -> bool:
        """True if at least one QuantizedLinear in ``model`` matches a loaded ANE shape."""
        inner = getattr(model, "model", model)
        for _, mod in inner.named_modules():
            if _eligible_module(mod) and _shape_kn(mod) in self._kn_supported:
                return True
        return False

    def prepare_for_model(self, model) -> bool:
        """Build the ordered next-weight prefetch maps for pipelined GPU dequantization."""
        inner = getattr(model, "model", model)
        ordered: list[nn.QuantizedLinear] = []
        prefetch: dict[int, tuple[nn.QuantizedLinear, ...]] = {}
        self._down_gain = {}

        # Walk layers in execution order when available (standard mlx-lm text/vlm layout).
        lm = getattr(inner, "language_model", inner)
        backbone = getattr(lm, "model", lm)
        layers = getattr(backbone, "layers", None)
        if layers is not None:
            prev_mlp_id: int | None = None
            for layer in layers:
                layer_attn: list[nn.QuantizedLinear] = []
                if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
                    la = layer.linear_attn
                    for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                        m = getattr(la, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
                            layer_attn.append(m)
                elif hasattr(layer, "self_attn"):
                    sa = layer.self_attn
                    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        m = getattr(sa, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
                            layer_attn.append(m)

                if prev_mlp_id is not None and layer_attn:
                    prefetch[prev_mlp_id] = (layer_attn[0],)
                    prev_mlp_id = None

                for i in range(len(layer_attn) - 1):
                    prefetch[id(layer_attn[i])] = (layer_attn[i + 1],)

                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    mlp_mods: list[nn.QuantizedLinear] = []
                    for attr in ("gate_proj", "up_proj", "down_proj"):
                        m = getattr(mlp, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
                            mlp_mods.append(m)
                    if self._eligible_mlp(mlp) is not None and len(mlp_mods) == 3:
                        self._down_gain[id(mlp.down_proj)] = _MLP_DOWN_GAIN
                        if layer_attn:
                            prefetch[id(layer_attn[-1])] = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
                        prev_mlp_id = id(mlp)
                    else:
                        if layer_attn and mlp_mods:
                            prefetch[id(layer_attn[-1])] = (mlp_mods[0],)
                        for i in range(len(mlp_mods) - 1):
                            prefetch[id(mlp_mods[i])] = (mlp_mods[i + 1],)
        else:
            for _, mod in inner.named_modules():
                if _eligible_module(mod) and _shape_kn(mod) in self._kn_supported:
                    ordered.append(mod)

        self._next_mod = {id(ordered[i]): ordered[i + 1] for i in range(len(ordered) - 1)}
        self._next_prefetch = prefetch
        in_mlp = {id(m) for tup in prefetch.values() if len(tup) == 3 for m in tup}
        self._unchecked = {id(m) for m in ordered if id(m) not in in_mlp and _cannot_overflow(m)}
        self.release_scratch()
        self.suspended = False           # a new model is a new session
        return bool(ordered)

    def benchmark_gain(self, model) -> tuple[bool, float]:
        """Measure 2048-row speedup vs GPU dequant+GEMM on the widest supported layer."""
        inner = getattr(model, "model", model)
        target_mod = None
        best_flops = 0
        for _, mod in inner.named_modules():
            if _eligible_module(mod):
                kn = _shape_kn(mod)
                if self._pick_m_ane(2048, kn[0], kn[1]) > 0:
                    flops = kn[0] * kn[1]
                    if flops > best_flops:
                        best_flops = flops
                        target_mod = mod
        if target_mod is None:
            return False, 1.0
        in_k, _ = _shape_kn(target_mod)
        x = mx.random.normal((2048, in_k)).astype(mx.bfloat16) * 0.1
        mx.eval(x)
        # Warm both paths
        for _ in range(2):
            w = mx.dequantize(
                target_mod["weight"], target_mod["scales"], target_mod["biases"],
                group_size=target_mod.group_size, bits=target_mod.bits,
            )
            mx.eval(x @ w.T)
            y_ane = self.matmul(target_mod, x)
            if y_ane is None:
                self.release_scratch()
                return False, 1.0
            mx.eval(y_ane)
        import time
        t0 = time.perf_counter()
        for _ in range(3):
            w = mx.dequantize(
                target_mod["weight"], target_mod["scales"], target_mod["biases"],
                group_size=target_mod.group_size, bits=target_mod.bits,
            )
            mx.eval(x @ w.T)
        t_gpu = (time.perf_counter() - t0) / 3
        t0 = time.perf_counter()
        for _ in range(3):
            y_ane = self.matmul(target_mod, x)
            mx.eval(y_ane)
        t_ane = (time.perf_counter() - t0) / 3
        self.release_scratch()
        gain = t_gpu / max(t_ane, 1e-6)
        return gain >= 1.15, float(gain)

    @staticmethod
    def _select_bucket(ms: list[int], rows: int, ane_frac: float) -> int:
        if not ms:
            return 0
        if ane_frac >= 0.99:
            return max(ms)
        target = rows * ane_frac
        # Closest bucket to target; ties resolve toward larger M (higher ANE utilization).
        return min(ms, key=lambda m: (abs(m - target), -m))

    def _pick_m_ane(self, rows: int, in_k: int, out_n: int, *, ane_frac: float = _DEFAULT_ANE_FRAC) -> int:
        if rows < 512:
            return 0
        ms = [
            m for (m, k, n) in self._model_paths
            if k == in_k and n == out_n and m <= rows and (m, k, n) not in self._failed_shapes
        ]
        return self._select_bucket(ms, rows, ane_frac)

    def _pick_m_mlp(self, rows: int, h: int, inter: int, *, ane_frac: float = _DEFAULT_ANE_FRAC) -> int:
        if rows < 512:
            return 0
        ms = [
            m for (m, hh, ii) in self._mlp_paths
            if hh == h and ii == inter and m <= rows and (m, hh, ii) not in self._failed_mlp_shapes
        ]
        return self._select_bucket(ms, rows, ane_frac)

    def can_accelerate(self, mod, rows: int) -> bool:
        """True if ``mod`` can execute on ANE for ``rows`` tokens right now."""
        if self.suspended or rows < 512 or not _eligible_module(mod):
            return False
        in_k, out_n = _shape_kn(mod)
        return self._pick_m_ane(rows, in_k, out_n) > 0

    def _get_out_buf(self, m_ane: int, out_n: int) -> tuple[tuple[int, int, int], mx.array]:
        key = (m_ane, out_n)
        slots = self._out_bufs.get(key)
        if slots is None:
            b0 = mx.zeros((m_ane, out_n), dtype=mx.float16)
            b1 = mx.zeros((m_ane, out_n), dtype=mx.float16)
            mx.eval(b0, b1)
            slots = (b0, b1)
            self._out_bufs[key] = slots
        idx = self._out_idx.get(key, 0)
        self._out_idx[key] = idx ^ 1
        slot_key = (m_ane, out_n, idx)
        prev_y = self._pending_out.pop(slot_key, None)
        if prev_y is not None:
            mx.eval(prev_y)
        return slot_key, slots[idx]

    def _enqueue_prefetch(self, key_id: int, gpu_tasks: list[mx.array]) -> None:
        targets = self._next_prefetch.get(key_id)
        if targets is None:
            nm = self._next_mod.get(key_id)
            targets = (nm,) if nm is not None else ()
        for nm in targets:
            nid = id(nm)
            if nid in self._prefetched:
                continue
            gain = self._down_gain.get(nid, 1.0)
            nw16 = _deq_fp16(nm, gain)
            self._prefetched[nid] = (nw16, gain)
            gpu_tasks.append(nw16)

    def _weights(self, mod: nn.QuantizedLinear, gain: float = 1.0) -> mx.array:
        """``mod``'s FP16 weights times ``gain``: the prefetched ones if they carry that gain."""
        w16, have = self._prefetched.pop(id(mod), (None, None))
        return w16 if have == gain else _deq_fp16(mod, gain)

    def matmul(
        self,
        mod: nn.QuantizedLinear,
        x: mx.array,
        *,
        ane_frac: float = _DEFAULT_ANE_FRAC,
        cache_full_input: bool = False,
        extra_gpu: list[mx.array] | None = None,
    ) -> mx.array | None:
        """Compute ``mod(x)`` via ANE+GPU co-execution, or return ``None`` to fall back."""
        if self.suspended:
            return None
        rows = x.size // x.shape[-1] if x.shape[-1] else 0
        if rows < 512:
            return None
        in_k = int(x.shape[-1])
        out_n = int(mod["weight"].shape[0])
        m_ane = self._pick_m_ane(rows, in_k, out_n, ane_frac=ane_frac)
        if m_ane == 0:
            return None
        handle = self._get_handle(m_ane, in_k, out_n)
        if not handle:
            return None

        lead = x.shape[:-1]
        mid = id(mod)
        x2 = x.reshape(rows, in_k)

        # Reuse (x16_buf, 1/scale) across sibling projections sharing the same input (gate/up, qkv/z).
        need_m = rows if cache_full_input else m_ane
        cached = self._last_inp_cache
        if cached is not None and cached[0] == id(x) and cached[3] >= m_ane:
            _, _, x16_buf, _, unscale = cached
            w16 = self._weights(mod)
            mx.eval(w16)
        else:
            x_slice = x2[:need_m]
            scale, unscale = _pow2_scale(x_slice)
            x16_buf = mx.contiguous((x_slice * scale).astype(mx.float16))
            w16 = self._weights(mod)
            mx.eval(x16_buf, w16, unscale)
            self._last_inp_cache = (id(x), x, x16_buf, need_m, unscale)

        slot_key, out_buf = self._get_out_buf(m_ane, out_n)

        # Launch GPU tail rows (native quantized matmul — no 100 MB FP16 DRAM contention),
        # any independent caller GPU work, and next-weight pre-dequant concurrently with ANE.
        gpu_tasks: list[mx.array] = []
        yg = None
        if rows > m_ane:
            yg = _qmm(mod, x2[m_ane:])
            gpu_tasks.append(yg)
        if extra_gpu:
            gpu_tasks.extend(extra_gpu)
        self._enqueue_prefetch(mid, gpu_tasks)
        if gpu_tasks:
            mx.async_eval(*gpu_tasks)

        rc = self._lib.ane_matmul_fp16(
            handle,
            _ptr_of(x16_buf), _ptr_of(w16), _ptr_of(out_buf),
            m_ane, in_k, out_n,
        )
        if rc != 0 or (mid not in self._unchecked and _overflowed(out_buf)):
            if yg is not None:
                mx.eval(yg)
            return None

        # Return lazy concat/cast so GPU fuses post-processing into the next op's eval;
        # the 2-slot buffer ring + _pending_out check prevents any buffer aliasing.
        ya = out_buf.astype(x.dtype) * unscale
        y = mx.concatenate([ya, yg], axis=0) if yg is not None else ya
        if "bias" in mod:
            y = y + mod["bias"]
        self._pending_out[slot_key] = y
        return y.reshape(*lead, out_n)

    def mlp(
        self,
        mlp_mod,
        x: mx.array,
        *,
        ane_frac: float = _DEFAULT_ANE_FRAC,
    ) -> mx.array | None:
        """Compute ``down(swiglu(gate(x), up(x)))`` via fused ANE SwiGLU + 4-bit GPU tail."""
        if self.suspended or not self._has_mlp_fn:
            return None
        rows = x.size // x.shape[-1] if x.shape[-1] else 0
        if rows < 512:
            return None
        hi = self._eligible_mlp(mlp_mod)
        if hi is None:
            return None
        h_dim, inter = hi
        m_ane = self._pick_m_mlp(rows, h_dim, inter, ane_frac=ane_frac)
        if m_ane == 0:
            return None
        handle = self._get_mlp_handle(m_ane, h_dim, inter)
        if not handle:
            return None

        g = mlp_mod.gate_proj
        u = mlp_mod.up_proj
        d = mlp_mod.down_proj
        lead = x.shape[:-1]
        x2 = x.reshape(rows, h_dim)

        wg16, wu16, wd16 = self._weights(g), self._weights(u), self._weights(d, _MLP_DOWN_GAIN)

        x_ane = x2[:m_ane]
        max_x = mx.max(mx.abs(x_ane))
        x16_a = mx.contiguous(x_ane.astype(mx.float16))
        mx.eval(x16_a, max_x, wg16, wu16, wd16)

        if float(max_x.item()) > _MLP_FP16_SAFE_MAX:
            # Put weights back so the scaled 3-call matmul fallback reuses them (it needs
            # `down_proj` without the gain, so that one is dequantized again).
            self._prefetched[id(g)] = (wg16, 1.0)
            self._prefetched[id(u)] = (wu16, 1.0)
            return None

        slot_key, out_buf = self._get_out_buf(m_ane, h_dim)

        gpu_tasks: list[mx.array] = []
        yg = None
        if rows > m_ane:
            xg = x2[m_ane:]
            yg = _qmm(d, _swiglu(_qmm(g, xg), _qmm(u, xg)))
            gpu_tasks.append(yg)
        self._enqueue_prefetch(id(mlp_mod), gpu_tasks)
        if gpu_tasks:
            mx.async_eval(*gpu_tasks)

        rc = self._lib.ane_mlp_fp16(
            handle,
            _ptr_of(x16_a), _ptr_of(wg16), _ptr_of(wu16), _ptr_of(wd16), _ptr_of(out_buf),
            m_ane, h_dim, inter,
        )
        if rc != 0 or _overflowed(out_buf):
            if yg is not None:
                mx.eval(yg)
            return None

        ya = out_buf.astype(x.dtype) * (1.0 / _MLP_DOWN_GAIN)
        y = mx.concatenate([ya, yg], axis=0) if yg is not None else ya
        self._pending_out[slot_key] = y
        return y.reshape(*lead, h_dim)

    def sdpa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        scale: float,
    ) -> mx.array | None:
        """Hybrid 8Q GPU (``split256``) + 8Q ANE causal SDPA for ``kv_len > q_len >= 1024``."""
        if self.suspended or not self._has_sdpa_fn:
            return None
        if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
            return None
        B, n_q, q_len, D = queries.shape
        B2, n_kv, kv_len, D2 = keys.shape
        if (B != 1 or B2 != 1 or n_q != 16 or n_kv != 4 or D != 256 or D2 != 256
                or abs(scale - (256 ** -0.5)) > 1e-6 or not (kv_len > q_len >= 1024)):
            return None
        n_blocks = q_len // 512
        if n_blocks < 1:
            return None
        kv_buckets = sorted(
            kv for (nq, nkv, ql, kv) in self._sdpa_paths
            if (nq, nkv, ql) == (8, 2, 512) and (nq, nkv, ql, kv) not in self._failed_sdpa_shapes
        )
        if not kv_buckets or kv_len > kv_buckets[-1]:
            return None

        ane_q_len = n_blocks * 512
        rem = q_len - ane_q_len
        prefix = kv_len - q_len

        block_kv_buckets: list[int] = []
        block_handles: list[int] = []
        for b in range(n_blocks):
            kv_end_b = prefix + (b + 1) * 512
            kv_b = next((kv for kv in kv_buckets if kv >= kv_end_b), None)
            if kv_b is None:
                return None
            h_b = self._get_sdpa_handle(8, 2, 512, kv_b)
            if not h_b:
                return None
            block_kv_buckets.append(kv_b)
            block_handles.append(h_b)

        q16_blocks = mx.contiguous(
            queries[:, 8:, :ane_q_len, :]
            .reshape(8, n_blocks, 512, 256)
            .transpose(1, 0, 2, 3)
            .astype(mx.float16)
        )
        k16_ane = mx.contiguous(keys[:, 2:, :kv_len, :].astype(mx.float16))
        v16_ane = mx.contiguous(values[:, 2:, :kv_len, :].astype(mx.float16))

        mx.eval(q16_blocks, k16_ane, v16_ane)

        # Stage into persistent per-kv_b contiguous (2, kv_b, 256) buffers for SAME-ptr CoreML speed.
        kv_ptrs: dict[int, tuple[int, int]] = {}
        k_src = _ptr_of(k16_ane)
        v_src = _ptr_of(v16_ane)
        src_head_bytes = kv_len * 256 * 2
        for kv_b in set(block_kv_buckets):
            k_buf, v_buf = self._get_sdpa_kv_bufs(kv_b)
            k_dst = _ptr_of(k_buf)
            v_dst = _ptr_of(v_buf)
            dst_head_bytes = kv_b * 256 * 2
            copy_bytes = min(kv_len, kv_b) * 256 * 2
            ctypes.memmove(k_dst, k_src, copy_bytes)
            ctypes.memmove(k_dst + dst_head_bytes, k_src + src_head_bytes, copy_bytes)
            ctypes.memmove(v_dst, v_src, copy_bytes)
            ctypes.memmove(v_dst + dst_head_bytes, v_src + src_head_bytes, copy_bytes)
            kv_ptrs[kv_b] = (k_dst, v_dst)

        slot_key, out_blocks = self._get_sdpa_out_buf(n_blocks)

        # Additive FP16 causal masks (use -1e4 instead of -inf for ANE FP16 safety),
        # built and executed one 512-row block at a time alongside 128-row GPU sub-chunks
        # to keep peak memory bounded instead of materializing all blocks/masks at once.
        zero_f16 = mx.array(0.0, dtype=mx.float16)
        neg_f16 = mx.array(-1e4, dtype=mx.float16)
        q_gpu, k_gpu, v_gpu = queries[:, :8], keys[:, :2], values[:, :2]
        q_base = _ptr_of(q16_blocks)
        out_base = _ptr_of(out_blocks)
        block_bytes = 8 * 512 * 256 * 2
        gpu_parts: list[mx.array] = []
        for b in range(n_blocks):
            kv_b = block_kv_buckets[b]
            b_start = b * 512
            b_end = b_start + 512
            r_idx = mx.arange(prefix + b_start, prefix + b_end, dtype=mx.int32)[:, None]
            c_idx = mx.arange(kv_b, dtype=mx.int32)[None, :]
            mask_b = mx.contiguous(mx.where(c_idx <= r_idx, zero_f16, neg_f16))
            mx.eval(mask_b)

            gpu_b_subs = [
                mx.fast.scaled_dot_product_attention(
                    q_gpu[:, :, s:min(s + 128, b_end), :],
                    k_gpu[:, :, :prefix + min(s + 128, b_end), :],
                    v_gpu[:, :, :prefix + min(s + 128, b_end), :],
                    scale=scale,
                    mask="causal",
                )
                for s in range(b_start, b_end, 128)
            ]
            mx.async_eval(*gpu_b_subs)

            k_ptr_b, v_ptr_b = kv_ptrs[kv_b]
            rc = self._lib.ane_sdpa_fp16(
                block_handles[b],
                q_base + b * block_bytes,
                k_ptr_b,
                v_ptr_b,
                _ptr_of(mask_b),
                out_base + b * block_bytes,
                8, 2, 512, kv_b, 256,
            )
            mx.eval(*gpu_b_subs)
            if rc != 0:
                return None
            gpu_parts.extend(gpu_b_subs)

        gpu_tail = None
        if rem > 0:
            gpu_tail_lo = [
                mx.fast.scaled_dot_product_attention(
                    q_gpu[:, :, s:min(s + 128, q_len), :],
                    k_gpu[:, :, :prefix + min(s + 128, q_len), :],
                    v_gpu[:, :, :prefix + min(s + 128, q_len), :],
                    scale=scale,
                    mask="causal",
                )
                for s in range(ane_q_len, q_len, 128)
            ]
            gpu_tail = mx.fast.scaled_dot_product_attention(
                queries[:, 8:, ane_q_len:, :],
                keys[:, 2:, :kv_len, :],
                values[:, 2:, :kv_len, :],
                scale=scale,
                mask="causal",
            )
            mx.eval(*gpu_tail_lo, gpu_tail)
            gpu_parts.extend(gpu_tail_lo)

        gpu_out = mx.concatenate(gpu_parts, axis=2)
        ane_out = out_blocks.transpose(1, 0, 2, 3).reshape(1, 8, ane_q_len, 256).astype(queries.dtype)
        if gpu_tail is not None:
            ane_out = mx.concatenate([ane_out, gpu_tail], axis=2)
        y = mx.concatenate([gpu_out, ane_out], axis=1)
        self._pending_out[slot_key] = y
        return y

    def end_chunk(self) -> None:
        """Drop transient pre-dequantized weights, input cache, and chunk-local scratch."""
        if self._pending_out:
            mx.eval(*self._pending_out.values())
            self._pending_out.clear()
        self._prefetched.clear()
        self._last_inp_cache = None
        self._out_bufs.clear()
        self._out_idx.clear()
        self._sdpa_out_bufs.clear()
        self._sdpa_out_idx.clear()
        self._sdpa_kv_bufs.clear()

    def release_scratch(self) -> None:
        """Free reusable ANE output and SDPA staging buffers so steady decode RAM adds 0 bytes."""
        self.end_chunk()

    def detach_model(self) -> None:
        """Drop all strong references to model layers so Engine.close() can free weights."""
        self.release_scratch()
        self._next_mod.clear()
        self._next_prefetch.clear()

    def release_models(self) -> None:
        """Drop model references and free all loaded CoreML MLModel handles + IOSurfaces."""
        self.detach_model()
        for h in self._handles.values():
            if h:
                self._lib.ane_free_model(h)
        self._handles.clear()
        for h in self._mlp_handles.values():
            if h:
                self._lib.ane_free_model(h)
        self._mlp_handles.clear()
        for h in self._sdpa_handles.values():
            if h:
                self._lib.ane_free_model(h)
        self._sdpa_handles.clear()

    def suspend(self) -> None:
        """Stop ANE co-prefill until the next :meth:`prepare_for_model` and free every CoreML
        handle. Sticky on purpose: a prefill already running holds this engine (``wide_matmul``
        captured it at entry), so freeing the handles alone let its next chunk reload them,
        and they then stayed loaded while ``/health`` reported ANE suspended."""
        self.suspended = True
        self.release_models()


_SINGLETON: ANEPrefillEngine | None = None
_SINGLETON_CHECKED = False


def get_ane_prefill() -> ANEPrefillEngine | None:
    """Return the process-wide ANEPrefillEngine if available and enabled, else None."""
    global _SINGLETON, _SINGLETON_CHECKED
    if not ANE_PREFILL_ENABLED:
        return None
    if _SINGLETON_CHECKED:
        return _SINGLETON
    _SINGLETON_CHECKED = True
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    pkg_dir = Path(__file__).resolve().parent
    lib_path = pkg_dir / "libane_mm.dylib"
    models_dir = pkg_dir / "data" / "ane_models"
    if not lib_path.is_file() or not models_dir.is_dir():
        return None
    try:
        eng = ANEPrefillEngine(lib_path, models_dir)
        if eng.loaded_shapes > 0:
            _SINGLETON = eng
    except Exception:  # noqa: BLE001 — optional accelerator must never break startup
        _SINGLETON = None
    return _SINGLETON


def release_singleton_models() -> None:
    """Release any model refs and CoreML handles held by the process-wide singleton."""
    if _SINGLETON is not None:
        _SINGLETON.release_models()
