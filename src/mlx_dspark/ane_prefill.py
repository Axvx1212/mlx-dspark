"""Apple Neural Engine (ANE) and Metal GPU hybrid prefill for affine quantized linears.

During wide prompt prefill (rows >= 512), the 16-core ANE executes dynamic FP16
``A @ B^T`` matrix multiplications through public ``CoreML.framework`` APIs and
zero-copy ``MLMultiArray`` buffers over MLX unified memory. The Metal GPU runs the
remaining rows and pre-dequantizes the next layer's weight at the same time.

Key behaviors:
  * Decode steps (rows < 512) bypass ANE and run on stock GPU kernels.
  * Any activation tile with max(|x|) > 32 scales down before FP16 conversion and
    scales back in the model's native dtype to prevent FP16 overflow.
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
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ANE_PREFILL_ENABLED = os.environ.get("MLX_DSPARK_ANE_PREFILL", "1").strip().lower() not in (
    "0", "false", "off", "no",
)

_FP16_SAFE_MAX = 32.0
_SUPPORTED_M = (1408, 1024, 512)
_SUPPORTED_KN = ((4096, 12288), (12288, 4096), (4096, 8192), (4096, 4096))


def _ptr_of(arr: mx.array) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(memoryview(arr)))


def _deq_fp16(mod) -> mx.array:
    return mx.dequantize(
        mod["weight"], mod["scales"], mod["biases"],
        group_size=mod.group_size, bits=mod.bits, dtype=mx.float16,
    )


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
        self._model_paths: dict[tuple[int, int, int], bytes] = {}
        self._handles: dict[tuple[int, int, int], int] = {}
        self._failed_shapes: set[tuple[int, int, int]] = set()
        for m in _SUPPORTED_M:
            for k, n in _SUPPORTED_KN:
                p = models_dir / f"mm_{m}_{k}_{n}.mlmodelc"
                if p.is_dir():
                    self._model_paths[(m, k, n)] = str(p).encode("utf-8")
        self._kn_supported: frozenset[tuple[int, int]] = frozenset(
            (k, n) for (_, k, n) in self._model_paths
        )
        self._next_mod: dict[int, nn.QuantizedLinear] = {}
        self._prefetched: dict[int, mx.array] = {}
        self._out_bufs: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        self._out_idx: dict[tuple[int, int], int] = {}
        self._pending_out: dict[tuple[int, int, int], mx.array] = {}
        self._last_inp_cache: tuple[int, int, mx.array, mx.array, mx.array] | None = None
        # Set by :meth:`suspend` (the memory guard's CRITICAL shed); cleared only by
        # :meth:`prepare_for_model`, i.e. the next model load. While set, :meth:`matmul`
        # falls back to the GPU and no CoreML model is (re)loaded.
        self.suspended = False

    @property
    def loaded_shapes(self) -> int:
        return len(self._model_paths)

    @property
    def active_handles(self) -> int:
        return len(self._handles)

    def _has_shape(self, m_ane: int, in_k: int, out_n: int) -> bool:
        key = (m_ane, in_k, out_n)
        return key in self._model_paths and key not in self._failed_shapes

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

    def supports_model(self, model) -> bool:
        """True if at least one QuantizedLinear in ``model`` matches a loaded ANE shape."""
        inner = getattr(model, "model", model)
        for _, mod in inner.named_modules():
            if _eligible_module(mod) and _shape_kn(mod) in self._kn_supported:
                return True
        return False

    def prepare_for_model(self, model) -> bool:
        """Build the ordered next-weight map for pipelined GPU pre-dequantization."""
        inner = getattr(model, "model", model)
        ordered: list[nn.QuantizedLinear] = []
        # Walk layers in execution order when available (standard mlx-lm text/vlm layout).
        lm = getattr(inner, "language_model", inner)
        backbone = getattr(lm, "model", lm)
        layers = getattr(backbone, "layers", None)
        if layers is not None:
            for layer in layers:
                if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
                    la = layer.linear_attn
                    for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                        m = getattr(la, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
                elif hasattr(layer, "self_attn"):
                    sa = layer.self_attn
                    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        m = getattr(sa, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    for attr in ("gate_proj", "up_proj", "down_proj"):
                        m = getattr(mlp, attr, None)
                        if m is not None and _eligible_module(m) and _shape_kn(m) in self._kn_supported:
                            ordered.append(m)
        else:
            for _, mod in inner.named_modules():
                if _eligible_module(mod) and _shape_kn(mod) in self._kn_supported:
                    ordered.append(mod)

        self._next_mod = {id(ordered[i]): ordered[i + 1] for i in range(len(ordered) - 1)}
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
                if self._has_shape(1408, kn[0], kn[1]):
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

    def _pick_m_ane(self, rows: int, in_k: int, out_n: int) -> int:
        if rows >= 1920 and self._has_shape(1408, in_k, out_n):
            return 1408
        if rows >= 1024 and self._has_shape(1024, in_k, out_n):
            return 1024
        if rows >= 512 and self._has_shape(512, in_k, out_n):
            return 512
        return 0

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

    def matmul(self, mod: nn.QuantizedLinear, x: mx.array) -> mx.array | None:
        """Compute ``mod(x)`` via ANE+GPU co-execution, or return ``None`` to fall back."""
        if self.suspended:
            return None
        rows = x.size // x.shape[-1] if x.shape[-1] else 0
        if rows < 512:
            return None
        in_k = int(x.shape[-1])
        out_n = int(mod["weight"].shape[0])
        m_ane = self._pick_m_ane(rows, in_k, out_n)
        if m_ane == 0:
            return None
        handle = self._get_handle(m_ane, in_k, out_n)
        if not handle:
            return None

        lead = x.shape[:-1]
        mid = id(mod)
        x2 = x.reshape(rows, in_k)

        # Reuse (x16_a, scale) across sibling projections sharing the same input (gate/up, qkv/z).
        cached = self._last_inp_cache
        if cached is not None and cached[0] == id(x) and cached[1] == m_ane:
            _, _, _, x16_a, scale = cached
            w16 = self._prefetched.pop(mid, None)
            if w16 is None:
                w16 = _deq_fp16(mod)
            mx.eval(w16)
        else:
            max_x = mx.max(mx.abs(x2))
            scale = mx.where(max_x > _FP16_SAFE_MAX, max_x / _FP16_SAFE_MAX,
                             mx.array(1.0, dtype=x2.dtype))
            x16_a = (x2[:m_ane] / scale).astype(mx.float16)
            w16 = self._prefetched.pop(mid, None)
            if w16 is None:
                w16 = _deq_fp16(mod)
            mx.eval(x16_a, w16, scale)
            self._last_inp_cache = (id(x), m_ane, x, x16_a, scale)

        slot_key, out_buf = self._get_out_buf(m_ane, out_n)

        # Launch GPU tail rows (including scaling/cast) + next-weight pre-dequant concurrently with ANE.
        gpu_tasks = []
        yg16 = None
        if rows > m_ane:
            yg16 = (x2[m_ane:] / scale).astype(mx.float16) @ w16.T
            gpu_tasks.append(yg16)
        nm = self._next_mod.get(mid)
        if nm is not None:
            nw16 = _deq_fp16(nm)
            self._prefetched[id(nm)] = nw16
            gpu_tasks.append(nw16)
        if gpu_tasks:
            mx.async_eval(*gpu_tasks)

        rc = self._lib.ane_matmul_fp16(
            handle,
            _ptr_of(x16_a), _ptr_of(w16), _ptr_of(out_buf),
            m_ane, in_k, out_n,
        )
        if rc != 0:
            if yg16 is not None:
                mx.eval(yg16)
            return None

        # Return lazy concat/cast so GPU fuses post-processing into the next layer's input eval;
        # the 2-slot buffer ring + _pending_out check prevents any buffer aliasing.
        y16 = mx.concatenate([out_buf, yg16], axis=0) if yg16 is not None else out_buf
        y = y16.astype(x.dtype) * scale
        if "bias" in mod:
            y = y + mod["bias"]
        self._pending_out[slot_key] = y
        return y.reshape(*lead, out_n)

    def end_chunk(self) -> None:
        """Drop transient pre-dequantized weights and input cache between prefill chunks."""
        if self._pending_out:
            mx.eval(*self._pending_out.values())
            self._pending_out.clear()
        self._prefetched.clear()
        self._last_inp_cache = None

    def release_scratch(self) -> None:
        """Free reusable ANE output buffers after prefill so steady decode RAM adds 0 bytes."""
        self.end_chunk()
        self._out_bufs.clear()
        self._out_idx.clear()

    def detach_model(self) -> None:
        """Drop all strong references to model layers so Engine.close() can free weights."""
        self.release_scratch()
        self._next_mod.clear()

    def release_models(self) -> None:
        """Drop model references and free all loaded CoreML MLModel handles + IOSurfaces."""
        self.detach_model()
        for h in self._handles.values():
            if h:
                self._lib.ane_free_model(h)
        self._handles.clear()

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
