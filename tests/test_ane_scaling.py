"""FP16's narrow range on the ANE (ane_prefill.py): inputs are scaled by exact powers of two so that
small products don't underflow, and outputs that overflow are caught and redone on the GPU."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_dspark import ane_prefill as A


def _f32(a):
    return np.array(a.astype(mx.float32))


# --------------------------------------------------------------------------- no ANE needed


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("peak", [0.004, 0.9999, 1.0, 1.9, 31.9, 32.0, 56.0, 127.9, 128.0, 1200.0, 60000.0])
def test_scale_is_an_exact_power_of_two_that_puts_the_peak_in_the_middle(dtype, peak):
    x = (mx.random.uniform(-1, 1, (64, 32)) * peak).astype(dtype)
    x[3, 5] = -peak                                        # the largest value may be negative
    s, inv = A._pow2_scale(x)
    assert s.dtype == inv.dtype == dtype
    s_, inv_ = float(s.item()), float(inv.item())
    assert np.log2(s_) == round(np.log2(s_)) and s_ * inv_ == 1.0
    assert 64 <= float(mx.abs(x).max().item()) * s_ < 128
    assert np.array_equal(_f32((x * s) * inv), _f32(x))    # not one value is rounded


def test_scale_of_a_zero_or_tiny_input_stays_finite():
    for x in (mx.zeros((4, 4), dtype=mx.bfloat16), mx.full((4, 4), 1e-30, dtype=mx.bfloat16)):
        s, inv = A._pow2_scale(x)
        assert float(s.item()) == 2.0**15 and float(inv.item()) == 2.0**-15


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, -np.nan])
def test_overflow_check_sees_every_kind_of_bad_value(bad):
    good = np.random.default_rng(0).normal(size=(64, 64)).astype(np.float16)
    good[0, :4] = [65504, -65504, 0.0, -0.0]               # FP16's largest values are fine
    buf = mx.array(good)
    mx.eval(buf)
    assert not A._overflowed(buf)
    good[63, 63] = bad
    buf = mx.array(good)
    mx.eval(buf)
    assert A._overflowed(buf)


def test_overflow_check_sees_a_row_the_ane_zeroed():
    good = np.random.default_rng(0).normal(size=(512, 4096)).astype(np.float16)
    good[:, ::3] = 0                                       # some zeros are nothing special
    for row, bad in ((None, False), (511, True)):
        if row is not None:
            good[row] = -0.0
        buf = mx.array(good)
        mx.eval(buf)
        assert A._overflowed(buf) is bad


@pytest.mark.parametrize("size,want", [(0.02, True), (0.05, True), (0.2, False), (5.0, False)])
def test_only_products_that_cannot_overflow_go_unchecked(size, want):
    """The proof has to hold for the worst input there is: every value at the peak, signs lined up
    with the heaviest row of weights."""
    m = _q(4096, 4096, size)
    assert A._cannot_overflow(m) is want
    if want:
        w = np.abs(_f32(_dense(m)))
        assert w.sum(axis=1).max() * 128 < 65504


def test_prefetched_weights_with_another_gain_are_never_used():
    """The fused MLP prefetches `down_proj` times 16. If the MLP then takes the three-matmul path,
    that path must not multiply with those."""
    mod = _q(4096, 4096)
    engine = SimpleNamespace(_prefetched={id(mod): (A._deq_fp16(mod, 16.0), 16.0)})
    plain = A.ANEPrefillEngine._weights(engine, mod)
    assert np.array_equal(_f32(plain), _f32(A._deq_fp16(mod))) and not engine._prefetched
    assert np.array_equal(_f32(A._deq_fp16(mod, 16.0)), 16 * _f32(plain))
    held = A._deq_fp16(mod, 16.0)
    engine._prefetched[id(mod)] = (held, 16.0)
    assert A.ANEPrefillEngine._weights(engine, mod, 16.0) is held


def test_saved_prefixes_are_tied_to_what_computed_them(monkeypatch):
    """A system prompt saved by a less exact prefill would otherwise be reused for months."""
    from test_engine_requests import _engine

    from mlx_dspark import generate as G

    engine = _engine("baseline")
    monkeypatch.setattr(G, "ANE_PREFILL", None)
    assert engine._persist_identity()["ane_prefill"] == 0
    monkeypatch.setattr(G, "ANE_PREFILL", object())
    assert engine._persist_identity()["ane_prefill"] == A.NUMERICS >= 2


# --------------------------------------------------------------------------- on the ANE


def _q(k, n, scale=0.02, seed=0):
    mx.random.seed(seed)
    m = nn.QuantizedLinear.from_linear(nn.Linear(k, n, bias=False), group_size=64, bits=4)
    w = (mx.random.normal((n, k)) * scale).astype(mx.float32)
    m.weight, m.scales, m.biases = mx.quantize(w, group_size=64, bits=4)
    m.scales, m.biases = m.scales.astype(mx.bfloat16), m.biases.astype(mx.bfloat16)
    mx.eval(m.parameters())
    return m


def _dense(m):
    return mx.dequantize(m.weight, m.scales.astype(mx.float32), m.biases.astype(mx.float32),
                         group_size=64, bits=4)


@pytest.fixture
def eng():
    engine = A.get_ane_prefill()
    if engine is None:
        pytest.skip("ANE prefill bridge or .mlmodelc bundles unavailable on this host")
    yield engine
    engine.release_scratch()


def _err(got, truth):
    got, truth = _f32(got), np.array(truth)
    return float(np.median(np.linalg.norm(got - truth, axis=-1) / np.linalg.norm(truth, axis=-1)))


@pytest.mark.parametrize("shape", [(4096, 4096), (4096, 8192), (12288, 4096)])
@pytest.mark.parametrize("size", [0.0005, 0.02, 1.0, 40.0])
def test_projection_is_as_exact_as_the_gpu_at_any_input_size(eng, shape, size):
    """Before: 1.7% off on inputs peaking near 2, 0.26% above 32, against the GPU's 0.2%."""
    m = _q(*shape)
    x = (mx.random.normal((1024, shape[0])) * size).astype(mx.bfloat16)
    truth = x.astype(mx.float32) @ _dense(m).T
    ane = eng.matmul(m, x, ane_frac=1.0)
    gpu = nn.QuantizedLinear.__call__(m, x)
    mx.eval(truth, ane, gpu)
    assert _err(ane, truth) < 1.15 * _err(gpu, truth)


class _MLP(nn.Module):
    def __init__(self, weights=0.02):
        super().__init__()
        self.gate_proj, self.up_proj = _q(4096, 12288, weights, 1), _q(4096, 12288, weights, 2)
        self.down_proj = _q(12288, 4096, weights, 3)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _mlp_truth(m, x):
    x = x.astype(mx.float32)
    return (nn.silu(x @ _dense(m.gate_proj).T) * (x @ _dense(m.up_proj).T)) @ _dense(m.down_proj).T


def test_mlp_with_small_products_is_as_exact_as_the_gpu(eng):
    """In the first layers the products inside `down_proj` are around 0.0001 and underflowed: 5.3%
    off on Ornith's layer 0 against the GPU's 0.4%. The gate sits near 18 here, where SiLU is the
    identity, so this sees the underflow and not how a bundle approximates SiLU."""
    m = _MLP()
    m.down_proj = _q(12288, 4096, 0.00001, 3)              # products of about 0.0002
    gate = (mx.random.normal((12288, 4096)) * 0.02).astype(mx.float32)
    gate[:, 0] = 0.3
    g = m.gate_proj
    g.weight, g.scales, g.biases = mx.quantize(gate, group_size=64, bits=4)
    g.scales, g.biases = g.scales.astype(mx.bfloat16), g.biases.astype(mx.bfloat16)
    x = (mx.random.normal((1, 1024, 4096)) * 0.08).astype(mx.bfloat16)
    x[..., 0] = 60
    gates = x.astype(mx.float32) @ _dense(g).T
    assert float(gates.min().item()) > 12
    truth, ane, gpu = _mlp_truth(m, x)[0], eng.mlp(m, x, ane_frac=1.0), m(x)
    mx.eval(truth, ane, gpu)
    assert _err(ane[0], truth) < _err(gpu[0], truth)       # 4.6 times it without the gain


@pytest.mark.parametrize("size", [3.0, 30.0, 3000.0, 1e6])
def test_an_overflow_goes_to_the_gpu_instead_of_into_the_model(eng, size):
    """One token far larger than the rest: past the limit the ANE writes inf, further out zeros.
    Both used to be passed on. Whatever comes back must be right."""
    x = np.random.default_rng(0).normal(size=(1024, 4096)).astype(np.float32)
    x[700] = 100                                           # sets the scale; its signs line up below
    m = _q(4096, 4096)
    m.weight, m.scales, m.biases = mx.quantize(
        mx.abs(mx.random.normal((4096, 4096))) * size / 100, group_size=64, bits=4)
    m.scales, m.biases = m.scales.astype(mx.bfloat16), m.biases.astype(mx.bfloat16)
    x = mx.array(x).astype(mx.bfloat16)
    truth = x.astype(mx.float32) @ _dense(m).T
    y = eng.matmul(m, x, ane_frac=1.0)
    mx.eval(truth)
    if y is None:
        assert size >= 30                                  # an ordinary size stays on the ANE
    else:
        assert size < 3000 and _err(y, truth) < 0.005


def test_an_overflowing_mlp_is_redone_right(eng):
    from mlx_dspark.wide_gemm import wide_matmul

    m = _MLP(weights=1.0)                                  # fifty times a real model's weights
    x = (mx.random.normal((1, 1024, 4096)) * 5).astype(mx.bfloat16)
    assert float(mx.abs(x).max().item()) < A._MLP_FP16_SAFE_MAX
    assert eng.mlp(m, x, ane_frac=1.0) is None
    with wide_matmul(None, ane=eng):
        y = m(x)
        mx.eval(y)
    assert _err(y[0], _mlp_truth(m, x)[0]) < 0.02
