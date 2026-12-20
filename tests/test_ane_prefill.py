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


if __name__ == "__main__":
    unittest.main()
