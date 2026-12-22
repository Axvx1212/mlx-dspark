"""Tests for fused zero-transient Metal FlashAttention causal prefill and 16 GB chunk capping."""

from __future__ import annotations

import mlx.core as mx
import pytest

from mlx_dspark import ane_prefill as ap
from mlx_dspark import sdpa_split as ss


def _ref_sdpa(q, k, v, scale: float):
    # Force MLX reference via chunked _orig so BF16 matches stock causal math.
    return ss.prefill_sdpa(q, k, v, scale=scale, block_size=64, _orig=ss._ORIG_SDPA)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hq,hk", [(16, 4), (24, 4), (4, 4)])
@pytest.mark.parametrize("q_len,kv_len", [(8, 64), (37, 512), (64, 1000), (361, 2048)])
def test_flash_prefill_sdpa_accuracy(dtype, hq, hk, q_len, kv_len):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    mx.random.seed(42)
    scale = 256 ** -0.5
    q = (mx.random.normal((1, hq, q_len, 256)) * 0.2).astype(dtype)
    k = (mx.random.normal((1, hk, kv_len, 256)) * 0.2).astype(dtype)
    v = (mx.random.normal((1, hk, kv_len, 256)) * 0.2).astype(dtype)
    mx.eval(q, k, v)
    assert ss.flash_prefill_eligible(q, k, v)
    got = ss.flash_prefill_sdpa(q, k, v, scale=scale)
    ref = _ref_sdpa(q, k, v, scale=scale)
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == dtype
    assert not bool(mx.any(mx.isnan(got)).item())
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    # BF16 ULP at short-KV output magnitude (~0.1) is ~5e-4; FP16 stays well under 2e-4.
    tol = 6e-4 if dtype == mx.bfloat16 else 2e-4
    assert max_diff < tol, f"max_diff={max_diff} >= {tol} for {(dtype, hq, hk, q_len, kv_len)}"


def test_flash_prefill_sdpa_1024_and_strided_kv_views():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    mx.random.seed(7)
    scale = 256 ** -0.5
    q = (mx.random.normal((1, 16, 1024, 256)) * 0.2).astype(mx.bfloat16)
    k_full = (mx.random.normal((1, 4, 2304, 256)) * 0.2).astype(mx.bfloat16)
    v_full = (mx.random.normal((1, 4, 2304, 256)) * 0.2).astype(mx.bfloat16)
    # Strided KVCache-style prefix slice (2048 < 2304)
    k = k_full[:, :, :2048, :]
    v = v_full[:, :, :2048, :]
    mx.eval(q, k_full, v_full)
    got = ss.prefill_sdpa(q, k, v, scale=scale)
    ref = _ref_sdpa(q, k, v, scale=scale)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 2e-4


def test_prefill_sdpa_dispatch_and_env_toggle(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    scale = 256 ** -0.5
    q = (mx.random.normal((1, 16, 128, 256)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((1, 4, 256, 256)) * 0.1).astype(mx.bfloat16)
    v = (mx.random.normal((1, 4, 256, 256)) * 0.1).astype(mx.bfloat16)
    mx.eval(q, k, v)

    called = []
    real_flash = ss.flash_prefill_sdpa

    def spy_flash(*args, **kwargs):
        called.append(True)
        return real_flash(*args, **kwargs)

    monkeypatch.setattr(ss, "flash_prefill_sdpa", spy_flash)
    ss.prefill_sdpa(q, k, v, scale=scale)
    assert called == [True]

    # Passing _orig explicitly bypasses FlashAttention (preserves mock-based tests).
    called.clear()
    mock_calls = []

    def mock_orig(qq, kk, vv, *, scale, mask):
        mock_calls.append((qq.shape[2], kk.shape[2]))
        return mx.zeros_like(qq)

    ss.prefill_sdpa(q, k, v, scale=scale, block_size=64, _orig=mock_orig)
    assert called == [] and len(mock_calls) == 2

    # Disabling via FLASH_PREFILL_ENABLED bypasses FlashAttention too.
    monkeypatch.setattr(ss, "FLASH_PREFILL_ENABLED", False)
    assert not ss.flash_prefill_eligible(q, k, v)


def test_default_preferred_chunk_scales_by_ram(monkeypatch):
    monkeypatch.delenv("MLX_DSPARK_ANE_PREFILL_CHUNK", raising=False)
    assert ap._default_preferred_chunk(16 * 1024 ** 3) == 2048
    assert ap._default_preferred_chunk(24 * 1024 ** 3) == 2048
    assert ap._default_preferred_chunk(32 * 1024 ** 3) == 4096
    assert ap._default_preferred_chunk(64 * 1024 ** 3) == 4096
    monkeypatch.setenv("MLX_DSPARK_ANE_PREFILL_CHUNK", "1536")
    assert ap._default_preferred_chunk(16 * 1024 ** 3) == 1536


@pytest.mark.parametrize("kv_len", [8192, 12288])
def test_flash_prefill_sdpa_8k_12k_and_greedy_argmax(kv_len):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    mx.random.seed(123 + kv_len)
    scale = 256 ** -0.5
    q = (mx.random.normal((1, 16, 512, 256)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 4, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, 4, kv_len, 256)) * 0.25).astype(mx.bfloat16)
    head_w = (mx.random.normal((16 * 256, 64)) * 0.05).astype(mx.bfloat16)
    mx.eval(q, k, v, head_w)

    got = ss.flash_prefill_sdpa(q, k, v, scale=scale)
    ref = _ref_sdpa(q, k, v, scale=scale)
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == mx.bfloat16
    assert not bool(mx.any(mx.isnan(got)).item())
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 5e-4, f"kv_len={kv_len}: max_diff={max_diff}"

    # Greedy token-ID agreement and logit diff through a linear output projection across 512 rows.
    got_flat = got.transpose(0, 2, 1, 3).reshape(512, 16 * 256)
    ref_flat = ref.transpose(0, 2, 1, 3).reshape(512, 16 * 256)
    got_logits = (got_flat @ head_w).astype(mx.float32)
    ref_logits = (ref_flat @ head_w).astype(mx.float32)
    max_abs_logit_diff = float(mx.max(mx.abs(got_logits - ref_logits)).item())
    assert max_abs_logit_diff < 5e-3, (
        f"kv_len={kv_len}: max_abs_logit_diff={max_abs_logit_diff}"
    )
    got_ids = mx.argmax(got_logits, axis=-1).tolist()
    ref_ids = mx.argmax(ref_logits, axis=-1).tolist()
    assert got_ids == ref_ids, f"greedy token-ID mismatch at kv_len={kv_len}"
