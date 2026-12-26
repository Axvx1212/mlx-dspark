"""Tests for Apple Neural Engine (ANE) + Metal GPU hybrid co-prefill (ane_prefill.py)."""

from __future__ import annotations

import ctypes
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

    def test_end_chunk_clears_scratch_buffers(self):
        eng = self._require_ane()
        mod = _qlinear(4096, 4096, bits=4, dtype=mx.bfloat16)
        x = (mx.random.normal((1, 1024, 4096)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        y = eng.matmul(mod, x)
        self.assertIsNotNone(y)
        mx.eval(y)
        # Seed SDPA scratch dicts as well so we verify end_chunk() clears all of them.
        eng._get_sdpa_out_buf(2)
        eng._get_sdpa_kv_bufs(4096)
        self.assertGreater(len(eng._out_bufs), 0)
        self.assertGreater(len(eng._sdpa_out_bufs), 0)
        self.assertGreater(len(eng._sdpa_kv_bufs), 0)
        eng.end_chunk()
        self.assertEqual(len(eng._out_bufs), 0)
        self.assertEqual(len(eng._out_idx), 0)
        self.assertEqual(len(eng._sdpa_out_bufs), 0)
        self.assertEqual(len(eng._sdpa_out_idx), 0)
        self.assertEqual(len(eng._sdpa_kv_bufs), 0)
        self.assertEqual(len(eng._prefetched), 0)
        self.assertIsNone(eng._last_inp_cache)

    def test_prefill_sdpa_bit_exact_and_scoped_gate(self):
        from mlx_dspark.sdpa_split import prefill_sdpa, prefill_sdpa_chunked

        sc = 256 ** -0.5
        q = (mx.random.normal((1, 4, 217, 256)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((1, 2, 1024, 256)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((1, 2, 1024, 256)) * 0.2).astype(mx.bfloat16)
        mx.eval(q, k, v)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
        got = prefill_sdpa(q, k, v, scale=sc, block_size=64)
        mx.eval(ref, got)
        self.assertEqual(got.shape, ref.shape)
        self.assertLess(float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()), 2e-4)

        # Gate check: fires when Hq * q_len * kv_len >= min_scores and kv_len > q_len > block_size.
        hits = []
        orig_sdpa = mx.fast.scaled_dot_product_attention

        def spy(qq, kk, vv, *, scale, mask=None, sinks=None, **kw):
            hits.append(int(qq.shape[2]))
            return orig_sdpa(qq, kk, vv, scale=scale, mask=mask, sinks=sinks, **kw)

        mx.fast.scaled_dot_product_attention = spy
        try:
            # Below min_scores -> single call untouched
            with prefill_sdpa_chunked(block_size=64, min_scores=4 * 217 * 1024 + 1):
                mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal"))
            self.assertEqual(hits, [217])
            # Equal kv_len == q_len -> single call untouched
            hits.clear()
            with prefill_sdpa_chunked(block_size=64, min_scores=1):
                mx.eval(mx.fast.scaled_dot_product_attention(q, k[:, :, :217, :], v[:, :, :217, :], scale=sc, mask="causal"))
            self.assertEqual(hits, [217])
            # Above min_scores and kv_len > q_len > 64 -> split into 64, 64, 64, 25
            hits.clear()
            with prefill_sdpa_chunked(block_size=64, min_scores=4 * 217 * 1024):
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
                mx.eval(out)
            self.assertEqual(hits, [64, 64, 64, 25])
            self.assertLess(float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()), 1e-4)
        finally:
            mx.fast.scaled_dot_product_attention = orig_sdpa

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

    def test_fast_deq4_fp16_matches_mx_dequantize(self):
        from mlx_dspark.ane_prefill import fast_deq4_fp16

        for dtype in (mx.bfloat16, mx.float16, mx.float32):
            mod = _qlinear(4096, 2048, bits=4, dtype=dtype)
            ref = mx.dequantize(
                mod["weight"], mod["scales"], mod["biases"],
                group_size=64, bits=4, dtype=mx.float16,
            )
            got = fast_deq4_fp16(mod["weight"], mod["scales"], mod["biases"])
            mx.eval(ref, got)
            self.assertEqual(got.shape, ref.shape)
            self.assertEqual(got.dtype, mx.float16)
            max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            self.assertLess(max_diff, 1e-3, f"dtype={dtype}")

    def test_fused_mlp_accuracy_and_overflow_fallback(self):
        from mlx_lm.models.qwen3_next import Qwen3NextMLP

        eng = self._require_ane()
        mlp = Qwen3NextMLP(4096, 12288)
        mlp.set_dtype(mx.bfloat16)
        nn.quantize(mlp, group_size=64, bits=4)
        mx.eval(mlp.parameters())

        # Normal range uses fused ANE SwiGLU MLP + 4-bit GPU tail
        x = (mx.random.normal((1, 1024, 4096)) * 0.05).astype(mx.bfloat16)
        mx.eval(x)
        ref = mlp(x)
        got = eng.mlp(mlp, x)
        self.assertIsNotNone(got)
        mx.eval(ref, got)
        self.assertEqual(got.shape, ref.shape)
        self.assertFalse(bool(mx.any(mx.isnan(got)).item()))
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.05)

        # Extreme activation (> 80) triggers fallback cleanly without losing accuracy path
        x_big = (mx.random.normal((1, 1024, 4096)) * 200.0).astype(mx.bfloat16)
        mx.eval(x_big)
        self.assertIsNone(eng.mlp(mlp, x_big))
        eng.release_scratch()

    def test_compiled_mlp_silu_is_accurate_in_every_bundle(self):
        """The ANE's own SiLU is a coarse table, off by up to 0.015 near +-0.5, and that was
        most of the ANE prefill's drift (docs/ANE_PREFILL.md). The bundles spell SiLU with
        tanh instead; this fails if one is stale, or if a CoreML / macOS update folds that
        back into the table. Selector weights make the graph return ``silu(x) * 1``."""
        import numpy as np

        from mlx_dspark.ane_prefill import _ptr_of

        eng = self._require_ane()
        shapes = sorted(eng._mlp_paths)
        if not eng._has_mlp_fn or not shapes:
            self.skipTest("no fused MLP bundles on this host")
        self.addCleanup(eng.release_models)
        self.assertEqual({(h, inter) for _, h, inter in shapes}, {(4096, 12288)})
        h, inter = 4096, 12288
        n = 4000                                    # x columns swept; the last one feeds `up`
        one = mx.array(1.0, dtype=mx.float16)
        i = mx.arange(n)
        wg = mx.zeros((inter, h), dtype=mx.float16)
        wu = mx.zeros((inter, h), dtype=mx.float16)
        wd = mx.zeros((h, inter), dtype=mx.float16)
        wg[i, i] = one
        wu[i, h - 1] = one
        wd[i, i] = one
        mx.eval(wg, wu, wd)
        for m, _, _ in shapes:
            with self.subTest(rows=m):
                v = np.linspace(-12, 12, m * n).reshape(m, n).astype(np.float16)
                x = np.zeros((m, h), dtype=np.float16)
                x[:, :n] = v
                x[:, h - 1] = 1.0
                x16 = mx.contiguous(mx.array(x))
                out = mx.zeros((m, h), dtype=mx.float16)
                mx.eval(x16, out)
                rc = eng._lib.ane_mlp_fp16(
                    eng._get_mlp_handle(m, h, inter),
                    _ptr_of(x16), _ptr_of(wg), _ptr_of(wu), _ptr_of(wd), _ptr_of(out),
                    m, h, inter,
                )
                self.assertEqual(rc, 0)
                v = v.astype(np.float64)
                err = np.array(out)[:, :n].astype(np.float64) - v / (1.0 + np.exp(-v))
                near = np.abs(v) < 2.0
                self.assertLess(np.abs(err).max(), 0.005)
                self.assertLess(np.sqrt(np.mean(err[near] ** 2)), 0.0015)

    def test_hybrid_sdpa_accuracy_and_non_multiple_q_len(self):
        eng = self._require_ane()
        sc = 256 ** -0.5
        # q_len=1150 exercises 2 ANE blocks (1024) + 126-row GPU tail, kv_len < 4096 bucket
        q = (mx.random.normal((1, 16, 1150, 256)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((1, 4, 3000, 256)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((1, 4, 3000, 256)) * 0.2).astype(mx.bfloat16)
        mx.eval(q, k, v)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
        got = eng.sdpa(q, k, v, scale=sc)
        self.assertIsNotNone(got)
        mx.eval(ref, got)
        self.assertEqual(got.shape, ref.shape)
        self.assertFalse(bool(mx.any(mx.isnan(got)).item()))
        self.assertFalse(bool(mx.any(mx.isinf(got)).item()))
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        self.assertLess(max_diff, 0.02)
        eng.release_scratch()

    def test_scoped_gdn_and_attn_hooks_accuracy_and_restore(self):
        from mlx_lm.models.cache import ArraysCache, KVCache
        from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
        from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP

        eng = self._require_ane()
        args = TextModelArgs(
            model_type="qwen3_5_text",
            hidden_size=4096,
            intermediate_size=12288,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=256,
            linear_num_value_heads=32,
            linear_num_key_heads=16,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            partial_rotary_factor=0.25,
            rope_theta=100000.0,
        )
        orig_gdn = GatedDeltaNet.__call__
        orig_attn = Qwen3NextAttention.__call__
        orig_mlp = Qwen3NextMLP.__call__

        gdn = GatedDeltaNet(args)
        gdn.set_dtype(mx.bfloat16)
        nn.quantize(
            gdn, group_size=64, bits=4,
            class_predicate=lambda p, m: isinstance(m, nn.Linear) and p not in ("in_proj_a", "in_proj_b"),
        )
        attn = Qwen3NextAttention(args)
        attn.set_dtype(mx.bfloat16)
        nn.quantize(attn, group_size=64, bits=4)
        mx.eval(gdn.parameters(), attn.parameters())

        x = (mx.random.normal((1, 1024, 4096)) * 0.05).astype(mx.bfloat16)
        mx.eval(x)

        # GDN reference vs hooked
        c_ref = ArraysCache(size=2)
        c_got = ArraysCache(size=2)
        y_gdn_ref = gdn(x, None, c_ref)
        mx.eval(y_gdn_ref)
        with wide_matmul(None, ane=eng):
            self.assertIsNot(GatedDeltaNet.__call__, orig_gdn)
            self.assertIsNot(Qwen3NextAttention.__call__, orig_attn)
            self.assertIsNot(Qwen3NextMLP.__call__, orig_mlp)
            y_gdn_got = gdn(x, None, c_got)
            mx.eval(y_gdn_got)
        self.assertIs(GatedDeltaNet.__call__, orig_gdn)
        self.assertIs(Qwen3NextAttention.__call__, orig_attn)
        self.assertIs(Qwen3NextMLP.__call__, orig_mlp)
        gdn_diff = float(mx.max(mx.abs(y_gdn_got.astype(mx.float32) - y_gdn_ref.astype(mx.float32))).item())
        self.assertLess(gdn_diff, 0.05)

        # FA reference vs hooked with existing KV prefix (kv=2048 > q=1024)
        k_pre = (mx.random.normal((1, 4, 1024, 256)) * 0.1).astype(mx.bfloat16)
        v_pre = (mx.random.normal((1, 4, 1024, 256)) * 0.1).astype(mx.bfloat16)
        mx.eval(k_pre, v_pre)
        ac_ref, ac_got = KVCache(), KVCache()
        ac_ref.update_and_fetch(mx.array(k_pre), mx.array(v_pre))
        ac_got.update_and_fetch(mx.array(k_pre), mx.array(v_pre))
        y_attn_ref = attn(x, "causal", ac_ref)
        mx.eval(y_attn_ref)
        with wide_matmul(None, ane=eng):
            y_attn_got = attn(x, "causal", ac_got)
            mx.eval(y_attn_got)
        attn_diff = float(mx.max(mx.abs(y_attn_got.astype(mx.float32) - y_attn_ref.astype(mx.float32))).item())
        self.assertLess(attn_diff, 0.05)
        self.assertEqual(ac_got.offset, ac_ref.offset)

        # Exception safety: hooks restored even on failure
        with self.assertRaises(RuntimeError), wide_matmul(None, ane=eng):
            raise RuntimeError("boom")
        self.assertIs(GatedDeltaNet.__call__, orig_gdn)
        self.assertIs(Qwen3NextAttention.__call__, orig_attn)
        self.assertIs(Qwen3NextMLP.__call__, orig_mlp)

        # Suspended bypass
        eng.suspended = True
        try:
            with wide_matmul(None, ane=eng):
                ac_sus = KVCache()
                ac_sus.update_and_fetch(mx.array(k_pre), mx.array(v_pre))
                y_sus = attn(x, "causal", ac_sus)
                mx.eval(y_sus)
            self.assertTrue(mx.array_equal(y_sus, y_attn_ref))
        finally:
            eng.suspended = False
        eng.release_scratch()

    def test_dflash_head_logits_matches_full_block(self):
        from mlx_dspark.dflash_model import DFlashConfig, DFlashDraftModel
        from mlx_dspark.generate import _dflash_head_logits

        cfg = DFlashConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=256,
            vocab_size=512,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=2048,
            num_target_layers=4,
            block_size=8,
            mask_token_id=0,
            target_layer_ids=[0, 1],
            layer_types=["full_attention", "full_attention"],
        )
        drafter = DFlashDraftModel(cfg)
        drafter.embed_tokens = nn.Embedding(512, 128)
        drafter.lm_head = nn.Linear(128, 512, bias=False)
        mx.eval(drafter.parameters())
        block = mx.array([[1, 0, 0, 0, 0, 0, 0, 0]])
        ctx = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
        mx.eval(ctx)
        c1, c2 = drafter.make_cache(), drafter.make_cache()
        ref = drafter(block, ctx, c1, logits_start=1)[0][:4]
        got = _dflash_head_logits(drafter, block, ctx, c2, 4)
        mx.eval(ref, got)
        self.assertEqual(got.shape, ref.shape)
        self.assertTrue(mx.array_equal(got, ref))


class _FakeLib:
    """Stands in for libane_mm.dylib: counts CoreML model handles, writes made-up numbers."""

    class _Fn:
        def __init__(self, fn):
            self.fn, self.argtypes, self.restype = fn, None, None

        def __call__(self, *a):
            return self.fn(*a)

    def __init__(self):
        self.live, self.loads, self._next = set(), 0, 1000
        self.ane_load_model = self._Fn(self._load)
        self.ane_free_model = self._Fn(self.live.discard)
        self.ane_matmul_fp16 = self._Fn(self._matmul)

    @staticmethod
    def _matmul(_handle, _x, _w, out, rows, _k, n):
        ctypes.memset(out, 0x3C, rows * n * 2)       # any numbers: all zeros would be an overflow
        return 0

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


class TestPrefillFlashNesting(unittest.TestCase):
    def test_prefill_sdpa_chunked_uses_flash_when_nested_in_sdpa_split_and_multirow(self):
        """Regression for AUD-067 (F-D01): nesting prefill_sdpa_chunked inside sdpa_split
        and multirow_attention (Ornith's live decode stack) must still invoke flash_prefill_sdpa."""
        from mlx_dspark import multirow_attn as mr
        from mlx_dspark import sdpa_split as ss

        if not ss.FLASH_PREFILL_ENABLED:
            self.skipTest("MLX_DSPARK_FLASH_PREFILL disabled")
        sc = 256 ** -0.5
        q = (mx.random.normal((1, 16, 128, 256)) * 0.2).astype(mx.bfloat16)
        k = (mx.random.normal((1, 4, 1024, 256)) * 0.2).astype(mx.bfloat16)
        v = (mx.random.normal((1, 4, 1024, 256)) * 0.2).astype(mx.bfloat16)
        mx.eval(q, k, v)

        calls = []
        orig_flash = ss.flash_prefill_sdpa

        def tracked_flash(*args, **kwargs):
            calls.append(1)
            return orig_flash(*args, **kwargs)

        ss.flash_prefill_sdpa = tracked_flash
        try:
            split_cfg = ss.SplitConfig(min_q=9, max_q=15, min_kv=4096, max_chunk=8)
            mr_cfg = mr.MultirowConfig(windows=(mr.Window(16, 4, 256, min_q=2, max_q=16, min_kv=1024),))
            with ss.sdpa_split(split_cfg), mr.multirow_attention(mr_cfg), ss.prefill_sdpa_chunked(
                block_size=64, min_scores=1,
            ):
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
                mx.eval(out)
            self.assertEqual(len(calls), 1)
        finally:
            ss.flash_prefill_sdpa = orig_flash


if __name__ == "__main__":
    unittest.main()
