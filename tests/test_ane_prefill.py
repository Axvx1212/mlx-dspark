"""Tests for Apple Neural Engine (ANE) + Metal GPU hybrid co-prefill (ane_prefill.py)."""

from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn

from mlx_dspark.ane_prefill import get_ane_prefill
from mlx_dspark.wide_gemm import active, wide_matmul


def _qlinear(in_k: int, out_n: int, *, bits: int = 4, bias: bool = False, dtype=mx.bfloat16):
    base = nn.Linear(in_k, out_n, bias=bias)
    base.set_dtype(dtype)
    q = nn.QuantizedLinear.from_linear(base, group_size=64, bits=bits)
    mx.eval(q.parameters())
    return q


def _gpu_ref(mod: nn.QuantizedLinear, x: mx.array) -> mx.array:
    w = mx.dequantize(
        mod["weight"], mod["scales"], mod["biases"],
        group_size=mod.group_size, bits=mod.bits,
    )
    y = x @ w.T
    if "bias" in mod:
        y = y + mod["bias"]
    mx.eval(y)
    return y


class TestANEPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = get_ane_prefill()

    def _require_ane(self):
        if self.eng is None:
            self.skipTest("ANE prefill bridge or .mlmodelc bundles unavailable on this host")
        return self.eng

    def test_accuracy_4096_12288_hybrid(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 12288, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((2048, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        ref = _gpu_ref(mod, x)
        got = eng.matmul(mod, x)
        self.assertIsNotNone(got)
        mx.eval(got)
        self.assertEqual(got.shape, ref.shape)
        self.assertEqual(got.dtype, mx.bfloat16)
        self.assertFalse(bool(mx.any(mx.isnan(got)).item()))
        self.assertFalse(bool(mx.any(mx.isinf(got)).item()))
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.05)
        eng.release_scratch()

    def test_accuracy_12288_4096_ksplit_hybrid(self):
        eng = self._require_ane()
        mod = _qlinear(12288, 4096, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((2048, 12288)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        ref = _gpu_ref(mod, x)
        got = eng.matmul(mod, x)
        self.assertIsNotNone(got)
        mx.eval(got)
        self.assertEqual(got.shape, ref.shape)
        self.assertFalse(bool(mx.any(mx.isnan(got)).item()))
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.05)
        eng.release_scratch()

    def test_overflow_scale_guard(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((2048, 4096)) * 1200.0).astype(mx.bfloat16)
        # Ensure extreme outlier values in both ANE slice and GPU tail slice
        mx.eval(x)
        ref = _gpu_ref(mod, x)
        got = eng.matmul(mod, x)
        self.assertIsNotNone(got)
        mx.eval(got)
        self.assertFalse(bool(mx.any(mx.isnan(got)).item()))
        self.assertFalse(bool(mx.any(mx.isinf(got)).item()))
        rel_err = float(
            (mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))
             / (mx.max(mx.abs(ref.astype(mx.float32))) + 1e-6)).item()
        )
        self.assertLess(rel_err, 0.02)
        eng.release_scratch()

    def test_bias_and_3d_input(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 4096, bits=4, bias=True, dtype=mx.bfloat16)
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        ref = _gpu_ref(mod, x)
        got = eng.matmul(mod, x)
        self.assertIsNotNone(got)
        mx.eval(got)
        self.assertEqual(got.shape, (1, 1024, 4096))
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.05)
        eng.release_scratch()

    def test_decode_width_and_unsupported_shape_fallback(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        for rows in (1, 8, 256, 511):
            x = mx.zeros((1, rows, 4096), dtype=mx.bfloat16)
            self.assertIsNone(eng.matmul(mod, x))
        unsupported = _qlinear(4096, 1024, bits=4, dtype=mx.bfloat16)
        x = mx.zeros((1, 2048, 4096), dtype=mx.bfloat16)
        self.assertIsNone(eng.matmul(unsupported, x))

    def test_wide_matmul_integration_and_scratch_cleanup(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 8192, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        ref = _gpu_ref(mod, x)
        self.assertFalse(active())
        with wide_matmul(None, ane=eng):
            self.assertTrue(active())
            got = mod(x)
            mx.eval(got)
            self.assertGreater(len(eng._out_bufs), 0)
        self.assertFalse(active())
        self.assertEqual(len(eng._out_bufs), 0)
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.05)

    def test_three_siblings_same_shape_no_aliasing(self):
        """Three lazy sibling projections sharing (m_ane, out_n) and x must not alias."""
        eng = self._require_ane()
        m1 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        m2 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        m3 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        r1, r2, r3 = _gpu_ref(m1, x), _gpu_ref(m2, x), _gpu_ref(m3, x)
        with wide_matmul(None, ane=eng):
            y1 = m1(x)
            y2 = m2(x)
            y3 = m3(x)
            mx.eval(y1, y2, y3)
        for got, ref in ((y1, r1), (y2, r2), (y3, r3)):
            max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            self.assertLess(max_diff, 0.05)

    def test_detach_and_release_models_drop_weight_refs_and_handles(self):
        """detach_model() drops strong layer refs; release_models() frees CoreML handles."""
        import gc
        import weakref

        eng = self._require_ane()
        eng.release_models()
        self.assertEqual(eng.active_handles, 0)

        class _Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
                self.l2 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)

        toy = _Toy()
        layer_ref = weakref.ref(toy.l2)
        self.assertTrue(eng.prepare_for_model(toy))
        self.assertGreater(len(eng._next_mod), 0)

        # Lazy handle load: only the used (1024, 4096, 4096) shape is loaded.
        x = (mx.random.normal((1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        y = eng.matmul(toy.l1, x)
        self.assertIsNotNone(y)
        mx.eval(y)
        self.assertEqual(eng.active_handles, 1)

        del toy
        eng.release_models()
        gc.collect()
        self.assertEqual(eng.active_handles, 0)
        self.assertEqual(len(eng._next_mod), 0)
        self.assertIsNone(layer_ref())

    def test_critical_shed_mid_prefill_keeps_ane_suspended_with_the_real_bridge(self):
        """The review's repro on the real bridge: a CRITICAL shed between two chunks of one
        prefill frees the handles, and the rest of that prefill must not reload them."""
        from types import SimpleNamespace

        from mlx_dspark import generate as gen
        from mlx_dspark.server import Engine

        eng = self._require_ane()
        eng.release_models()

        class _Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.l1 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
                self.l2 = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)

        toy = _Toy()
        eng.prepare_for_model(toy)
        saved = gen.ANE_PREFILL
        gen.ANE_PREFILL = eng
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        holder = SimpleNamespace(cpu_split=None, cpu_split_suspended=None,
                                 ane_prefill=True, ane_prefill_suspended=False)
        try:
            with wide_matmul(None, ane=gen.ANE_PREFILL):
                mx.eval(toy.l1(x))
                eng.end_chunk()
                self.assertEqual(eng.active_handles, 1)
                self.assertEqual(Engine._on_memory_shed(holder, "critical"),
                                 {"ane_prefill": "suspended"})
                self.assertEqual(eng.active_handles, 0)
                y = toy.l2(x)                            # next chunk of the SAME prefill
                mx.eval(y)
                self.assertEqual(eng.active_handles, 0)
                ref = _gpu_ref(toy.l2, x)
                self.assertLess(float(mx.max(mx.abs(y.astype(mx.float32)
                                                    - ref.astype(mx.float32))).item()), 0.05)
            self.assertEqual(eng.active_handles, 0)
            self.assertIsNone(eng.matmul(toy.l1, x.reshape(1024, 4096)))
        finally:
            gen.ANE_PREFILL = saved
            eng.release_models()
            eng.prepare_for_model(nn.Module())           # a new model resumes the engine
            eng.detach_model()
        self.assertFalse(eng.suspended)


class _FakeLib:
    """Stands in for libane_mm.dylib: counts CoreML model handles, computes nothing."""

    class _Fn:
        def __init__(self, fn):
            self.fn, self.argtypes, self.restype = fn, None, None

        def __call__(self, *a):
            return self.fn(*a)

    def __init__(self):
        self.live, self.loads, self._next = set(), 0, 1000
        self.ane_load_model = self._Fn(self._load)
        self.ane_free_model = self._Fn(self.live.discard)
        self.ane_matmul_fp16 = self._Fn(lambda *a: 0)

    def _load(self, path):
        self._next += 1
        self.loads += 1
        self.live.add(self._next)
        return self._next


class TestANESuspendWithFakeBridge(unittest.TestCase):
    """Model- and CoreML-free: the handle accounting of a CRITICAL shed mid-prefill."""

    def setUp(self):
        import ctypes
        import tempfile
        from pathlib import Path

        from mlx_dspark import ane_prefill as A

        self.lib = _FakeLib()
        self._tmp = tempfile.TemporaryDirectory()
        models = Path(self._tmp.name)
        (models / "mm_1024_4096_4096.mlmodelc").mkdir()
        orig = ctypes.CDLL
        ctypes.CDLL = lambda *_a, **_k: self.lib
        try:
            self.eng = A.ANEPrefillEngine(Path("/nonexistent/libane_mm.dylib"), models)
        finally:
            ctypes.CDLL = orig
        self.assertEqual(self.eng.loaded_shapes, 1)

    def tearDown(self):
        self._tmp.cleanup()

    def test_critical_shed_mid_prefill_stops_reloading_handles(self):
        from types import SimpleNamespace

        from mlx_dspark import generate as gen
        from mlx_dspark import wide_gemm
        from mlx_dspark.server import Engine

        l1, l2 = _qlinear(4096, 4096), _qlinear(4096, 4096)
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        saved_ane, saved_cpu = gen.ANE_PREFILL, gen.CPU_SPLIT
        gen.ANE_PREFILL, gen.CPU_SPLIT = self.eng, {"min_rows": 512, "fracs": {512: 0.25}}
        holder = SimpleNamespace(cpu_split=gen.CPU_SPLIT, cpu_split_suspended=None,
                                 ane_prefill=True, ane_prefill_suspended=False)
        try:
            with wide_matmul(None, cpu_split=gen.CPU_SPLIT, ane=gen.ANE_PREFILL):
                mx.eval(l1(x))                                # chunk 1 on ANE+GPU
                self.eng.end_chunk()
                self.assertEqual((self.eng.active_handles, len(self.lib.live)), (1, 1))
                ev = Engine._on_memory_shed(holder, "critical")
                self.assertEqual(ev, {"cpu_split": "suspended", "ane_prefill": "suspended"})
                self.assertEqual((self.eng.active_handles, len(self.lib.live)), (0, 0))
                self.assertIsNone(wide_gemm._ane)            # off this prefill's context too
                self.assertIsNone(wide_gemm._cpu_split)
                y = l2(x)                                     # chunk 2 of the SAME prefill
                mx.eval(y)
                self.assertEqual((self.eng.active_handles, len(self.lib.live)), (0, 0))
                self.assertEqual(self.lib.loads, 1)
                self.assertTrue(mx.array_equal(y, nn.QuantizedLinear.__call__(l2, x)))
            self.assertEqual(len(self.lib.live), 0)           # nothing held after the prefill
            # a later prefill that still holds the engine (or a stray caller) cannot reload
            self.assertTrue(self.eng.suspended)
            self.assertIsNone(self.eng.matmul(l1, x))
            self.assertIsNone(self.eng._get_handle(1024, 4096, 4096))
            self.assertEqual(self.lib.loads, 1)
            self.assertIsNone(gen.ANE_PREFILL)
            self.assertTrue(holder.ane_prefill_suspended)

            # the next model load resumes ANE co-prefill
            self.eng.prepare_for_model(nn.Module())
            self.assertFalse(self.eng.suspended)
            self.assertIsNotNone(self.eng.matmul(l1, x))
            self.assertEqual((self.eng.active_handles, self.lib.loads), (1, 2))
        finally:
            gen.ANE_PREFILL, gen.CPU_SPLIT = saved_ane, saved_cpu
            self.eng.release_models()


if __name__ == "__main__":
    unittest.main()
