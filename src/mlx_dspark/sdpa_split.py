"""Split a wide-verify SDPA into narrow sub-calls to dodge mlx's multi-row cliff.

mlx's `mx.fast.scaled_dot_product_attention` picks a good few-row path for q_len up to
~5, then falls off a **cliff** at q_len 6 (measured on M4 Pro / mlx 0.32.1, Qwen3.8 shape
Hq=24 Hk=4 D=256, L=32k: q5 2.48 ms -> q6 7.09 ms, ~2.9x, flat through q15, tiled path
recovers only at q16). Speculative verify at cap 6-8 lands exactly in that cliff, which is
the whole of our documented cap-7 -> 0.53x-at-32k long-context collapse. A verify width of 4 or less never feels it (a depth-3 native-MTP cap sits at width 4, below the cliff).

Each query row's attention is **independent** (row i attends to all KV with row i's query
only), so splitting the q_len rows into <=`max_chunk`-row sub-calls and concatenating is
equivalent per row — the only difference is bf16 reduction order, i.e. fp-tie class, which
the lossless verify loop already tolerates (the target verifies every token). Measured win
(M4 Pro, L=32k): width 6 ~2.2x, width 7 ~2.0x, width 8 ~1.9x on the attention call;
1.5-1.8x at 16k, 1.5-1.6x at 8k.

This is NOT a custom Metal kernel. It is a scoped monkeypatch of
`mx.fast.scaled_dot_product_attention` (mirroring `small_m_qmm.small_m_matmul`), active only
during generation, that routes calls whose q_len is in the measured cliff window and whose
KV is long enough to matter through the split; every other call (prefill's wide q, q_len-1
decode, the short-context drafter) passes straight through unchanged. The cliff is a
kernel-path-selection artifact of (mlx version x GPU), so the window is **measured**
(`measure_split_window`) and empties to a no-op where no cliff exists — never a regression.

The GQA-group-sharing "v2" idea was measured and rejected: mlx already reads unique KV once
per KV head and broadcasts to the group (Hk=4 is 3.8x faster than Hk=24 at q1), so there is
no redundant DRAM traffic to reclaim. See NOTES "SDPA verify-split".
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass

import mlx.core as mx

FLASH_PREFILL_ENABLED = os.environ.get("MLX_DSPARK_FLASH_PREFILL", "1").strip().lower() not in (
    "0", "false", "off", "no",
)

# The real kernel, captured at import so the split sub-calls never re-enter the patch.
_ORIG_SDPA = mx.fast.scaled_dot_product_attention


@dataclass(frozen=True)
class SplitConfig:
    """Measured cliff window. Split fires iff ``min_q <= q_len <= max_q`` and
    ``kv_len >= min_kv`` — for an ARRAY-masked call (a tree verify, a sliding-window drafter)
    from ``masked_min_q`` instead, when set: mlx 0.32.5's mid-row kernels moved the causal
    cliff (Qwen3.8's 24/4/256 on an M4 Pro: q 6 -> 9) but not its masked path's, which still
    leaves the vector kernel past ``max_chunk`` rows (8-row masked call at 16k: 3.7 ms on both
    0.32.4 and 0.32.5, 0.90 causal on 0.32.5). ``max_chunk`` bounds each sub-call's q_len
    (must be < min_q so a chunk never re-triggers the cliff)."""
    min_q: int = 6
    max_q: int = 15
    min_kv: int = 4096
    max_chunk: int = 5
    masked_min_q: int | None = None


def _partition(q_len: int, max_chunk: int) -> list[int]:
    """Balanced split of ``q_len`` into ceil(q_len/max_chunk) chunks (larger chunks first).
    Balanced is near-optimal for the measured cost curve and dead simple; a per-machine DP
    over the measured cost(q) could shave a few % but isn't worth the complexity yet."""
    n = max(1, math.ceil(q_len / max_chunk))
    base, rem = divmod(q_len, n)
    return [base + 1] * rem + [base] * (n - rem)


def split_sdpa(q, k, v, *, scale, mask=None, sinks=None, cfg: SplitConfig, _orig=None, **kw):
    """Equivalent to ``scaled_dot_product_attention`` but computes the q rows in
    <=cfg.max_chunk-row sub-calls when the (q_len, kv_len) gate says the cliff bites.
    fp-tie class (reduction-order only). Falls back to a single call otherwise."""
    orig = _orig or _ORIG_SDPA
    q_len = q.shape[-2]
    kv_len = k.shape[-2]
    is_str_mask = isinstance(mask, str)          # "causal"
    is_arr_mask = isinstance(mask, mx.array)
    lo = cfg.masked_min_q if (is_arr_mask and cfg.masked_min_q) else cfg.min_q
    if not (lo <= q_len <= cfg.max_q and kv_len >= cfg.min_kv):
        return orig(q, k, v, scale=scale, mask=mask, sinks=sinks, **kw)

    if is_arr_mask:
        mq = mask.shape[-2]
        if mq not in (1, q_len):                 # unexpected shape -> don't risk it
            return orig(q, k, v, scale=scale, mask=mask, sinks=sinks, **kw)

    outs = []
    off = 0
    for p in _partition(q_len, cfg.max_chunk):
        qc = q[..., off:off + p, :]
        if mask is None:
            oc = orig(qc, k, v, scale=scale, mask=None, sinks=sinks, **kw)
        elif is_str_mask:                        # causal: the p chunk rows are the LAST p
            end = kv_len - q_len + off + p       # keys they can see -> slice + reuse "causal"
            oc = orig(qc, k[..., :end, :], v[..., :end, :],
                      scale=scale, mask=mask, sinks=sinks, **kw)
        else:                                    # array mask: slice q rows, keep full KV
            mc = mask if mask.shape[-2] == 1 else mask[..., off:off + p, :]
            oc = orig(qc, k, v, scale=scale, mask=mc, sinks=sinks, **kw)
        outs.append(oc)
        off += p
    return mx.concatenate(outs, axis=-2)


# ---- scoped patch (mirrors small_m_qmm.small_m_matmul) --------------------------------

_ACTIVE: SplitConfig | None = None


def _patched_call(q, k, v, *, scale, mask=None, sinks=None, **kw):
    cfg = _ACTIVE
    if cfg is None:
        return _ORIG_SDPA(q, k, v, scale=scale, mask=mask, sinks=sinks, **kw)
    return split_sdpa(q, k, v, scale=scale, mask=mask, sinks=sinks, cfg=cfg, _orig=_ORIG_SDPA, **kw)


@contextlib.contextmanager
def sdpa_split(cfg: SplitConfig | None):
    """Route ``mx.fast.scaled_dot_product_attention`` through the split while active.
    No-op when ``cfg`` is None or already installed (nests cleanly)."""
    global _ACTIVE
    if cfg is None or mx.fast.scaled_dot_product_attention is _patched_call:
        yield
        return
    prev = mx.fast.scaled_dot_product_attention
    prev_cfg = _ACTIVE
    _ACTIVE = cfg
    mx.fast.scaled_dot_product_attention = _patched_call
    try:
        yield
    finally:
        mx.fast.scaled_dot_product_attention = prev
        _ACTIVE = prev_cfg


def patchable() -> bool:
    """True iff mx.fast.scaled_dot_product_attention can be monkeypatched on this build."""
    try:
        orig = mx.fast.scaled_dot_product_attention
        mx.fast.scaled_dot_product_attention = orig
        return True
    except (AttributeError, TypeError):
        return False


_FLASH_PREFILL_DS4_BK32_SRC = r"""
    constexpr int DT = DH / 8 / 4;             // 8 tiles (64 dims per sg)
    constexpr int GQA_PER_TG = NSG / 4;        // 1 (NSG=4) or 2 (NSG=8)
    constexpr int BQ = 8;
    const int L  = k_shape[2];
    const int prefix = L - QL_ORIG;

    const int qblk = (int)threadgroup_position_in_grid.x;
    const int hblk = (int)threadgroup_position_in_grid.y;
    const int b    = (int)threadgroup_position_in_grid.z;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = tid >> 5;
    const uint lane = tid & 31;

    const int tile_idx = (int)sg >> 2;
    const int dh       = (int)sg & 3;
    const int d0       = dh * 64;

    const int gqa_groups_per_hk = GQA / GQA_PER_TG;
    const int hk = hblk / gqa_groups_per_hk;
    const int hq = hk * GQA + (hblk % gqa_groups_per_hk) * GQA_PER_TG + tile_idx;
    const int q0 = qblk * BQ;

    const int64_t qsb = q_strides[0], qsh = q_strides[1], qss = q_strides[2];
    const int64_t ksb = k_strides[0], ksh = k_strides[1], kss = k_strides[2];
    const int64_t vsb = v_strides[0], vsh = v_strides[1], vss = v_strides[2];

    const device T* qb = q + b * qsb + hq * qsh + (int64_t)q0 * qss + d0;
    const device T* kb = k + b * ksb + hk * ksh + d0;
    const device T* vb = v + b * vsb + hk * vsh + d0;

    simdgroup_matrix<T, 8, 8> Qf[DT];
    for (int dt = 0; dt < DT; ++dt) simdgroup_load(Qf[dt], qb + dt * 8, qss);
    simdgroup_matrix<float, 8, 8> Of[DT];
    for (int dt = 0; dt < DT; ++dt) Of[dt] = simdgroup_matrix<float, 8, 8>(0);

    // Double-buffered score exchange across the 4 d-split simdgroups (8KB NSG=4, 16KB NSG=8).
    threadgroup float sbuf[2 * NSG * 256];

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    const int qi = q0 + fm;
    const int kmax = prefix + min(qi, QL_ORIG - 1);
    const int full_end = min(L, prefix + qblk * BQ);
    const int blk_end  = min(L, prefix + min((qblk + 1) * BQ, QL_ORIG));
    const float sc = scale[0] * 1.4426950408889634f;
    const int base_sg = tile_idx * 4;

    float m = -1e30f, l = 0.0f;
    int it = 0;
    const int fast_lim = (full_end / 32) * 32;

    for (int kt = 0; kt < fast_lim; kt += 32, ++it) {
        simdgroup_matrix<float, 8, 8> S0(0), S1(0), S2(0), S3(0);
        const device T* kp = kb + (int64_t)kt * kss;
        for (int dt = 0; dt < DT; ++dt) {
            simdgroup_matrix<T, 8, 8> K0, K1, K2, K3;
            simdgroup_load(K0, kp + dt * 8,            kss, ulong2(0, 0), true);
            simdgroup_load(K1, kp +  8 * kss + dt * 8, kss, ulong2(0, 0), true);
            simdgroup_load(K2, kp + 16 * kss + dt * 8, kss, ulong2(0, 0), true);
            simdgroup_load(K3, kp + 24 * kss + dt * 8, kss, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
            simdgroup_multiply_accumulate(S2, Qf[dt], K2, S2);
            simdgroup_multiply_accumulate(S3, Qf[dt], K3, S3);
        }
        threadgroup float* mine = sbuf + ((it & 1) * NSG + sg) * 256;
        simdgroup_store(S0, mine,       8);
        simdgroup_store(S1, mine +  64, 8);
        simdgroup_store(S2, mine + 128, 8);
        simdgroup_store(S3, mine + 192, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[8] = {S0.thread_elements()[0], S0.thread_elements()[1],
                      S1.thread_elements()[0], S1.thread_elements()[1],
                      S2.thread_elements()[0], S2.thread_elements()[1],
                      S3.thread_elements()[0], S3.thread_elements()[1]};
        for (int o = 1; o < 4; ++o) {
            threadgroup float* th = sbuf + ((it & 1) * NSG + base_sg + ((dh + o) & 3)) * 256;
            s[0] += th[      fm * 8 + fn    ]; s[1] += th[      fm * 8 + fn + 1];
            s[2] += th[ 64 + fm * 8 + fn    ]; s[3] += th[ 64 + fm * 8 + fn + 1];
            s[4] += th[128 + fm * 8 + fn    ]; s[5] += th[128 + fm * 8 + fn + 1];
            s[6] += th[192 + fm * 8 + fn    ]; s[7] += th[192 + fm * 8 + fn + 1];
        }
        for (int j = 0; j < 8; ++j) s[j] *= sc;
        float mx_ = max(max(max(s[0], s[1]), max(s[2], s[3])),
                        max(max(s[4], s[5]), max(s[6], s[7])));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));
        const float mn = max(m, mx_);
        const float f = fast::exp2(m - mn);
        float ps = 0.0f;
        for (int j = 0; j < 8; ++j) { s[j] = fast::exp2(s[j] - mn); ps += s[j]; }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;
        simdgroup_matrix<T, 8, 8> P0, P1, P2, P3;
        P0.thread_elements()[0] = (T)s[0]; P0.thread_elements()[1] = (T)s[1];
        P1.thread_elements()[0] = (T)s[2]; P1.thread_elements()[1] = (T)s[3];
        P2.thread_elements()[0] = (T)s[4]; P2.thread_elements()[1] = (T)s[5];
        P3.thread_elements()[0] = (T)s[6]; P3.thread_elements()[1] = (T)s[7];
        const device T* vp = vb + (int64_t)kt * vss;
        for (int dt = 0; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<T, 8, 8> V0, V1, V2, V3;
            simdgroup_load(V0, vp + dt * 8,            vss);
            simdgroup_load(V1, vp +  8 * vss + dt * 8, vss);
            simdgroup_load(V2, vp + 16 * vss + dt * 8, vss);
            simdgroup_load(V3, vp + 24 * vss + dt * 8, vss);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P2, V2, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P3, V3, Of[dt]);
        }
    }

    for (int kt = fast_lim; kt < blk_end; kt += 16, ++it) {
        const int ld = (kt + 16 <= L) ? kt : max(0, L - 16);
        simdgroup_matrix<float, 8, 8> S0(0), S1(0);
        const device T* kp = kb + (int64_t)ld * kss;
        for (int dt = 0; dt < DT; ++dt) {
            simdgroup_matrix<T, 8, 8> K0, K1;
            simdgroup_load(K0, kp + dt * 8, kss, ulong2(0, 0), true);
            simdgroup_load(K1, kp + 8 * kss + dt * 8, kss, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }
        threadgroup float* mine = sbuf + ((it & 1) * NSG + sg) * 256;
        simdgroup_store(S0, mine,      8);
        simdgroup_store(S1, mine + 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[4] = {S0.thread_elements()[0], S0.thread_elements()[1],
                      S1.thread_elements()[0], S1.thread_elements()[1]};
        for (int o = 1; o < 4; ++o) {
            threadgroup float* th = sbuf + ((it & 1) * NSG + base_sg + ((dh + o) & 3)) * 256;
            s[0] += th[     fm * 8 + fn    ]; s[1] += th[     fm * 8 + fn + 1];
            s[2] += th[64 + fm * 8 + fn    ]; s[3] += th[64 + fm * 8 + fn + 1];
        }
        float mx_ = -INFINITY;
        for (int j = 0; j < 4; ++j) {
            const int key = ld + (j >> 1) * 8 + fn + (j & 1);
            s[j] = (key < kt || key > kmax || key >= blk_end) ? -INFINITY : s[j] * sc;
            mx_ = max(mx_, s[j]);
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));
        const float mn = max(m, mx_);
        const float f = fast::exp2(m - mn);
        float ps = 0.0f;
        for (int j = 0; j < 4; ++j) { s[j] = fast::exp2(s[j] - mn); ps += s[j]; }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;
        simdgroup_matrix<T, 8, 8> P0, P1;
        P0.thread_elements()[0] = (T)s[0]; P0.thread_elements()[1] = (T)s[1];
        P1.thread_elements()[0] = (T)s[2]; P1.thread_elements()[1] = (T)s[3];
        const device T* vp = vb + (int64_t)ld * vss;
        for (int dt = 0; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<T, 8, 8> V0, V1;
            simdgroup_load(V0, vp + dt * 8, vss);
            simdgroup_load(V1, vp + 8 * vss + dt * 8, vss);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* ob = out + ((int64_t)(b * HQ + hq) * QL_PAD + q0) * DH + d0;
    for (int dt = 0; dt < DT; ++dt) {
        simdgroup_matrix<T, 8, 8> Ot;
        Ot.thread_elements()[0] = (T)(Of[dt].thread_elements()[0] * inv_l);
        Ot.thread_elements()[1] = (T)(Of[dt].thread_elements()[1] * inv_l);
        simdgroup_store(Ot, ob + dt * 8, DH);
    }
"""

_FLASH_PREFILL_KERNEL = None
_FLASH_PREFILL_FAILED = False


def _get_flash_prefill_kernel():
    global _FLASH_PREFILL_KERNEL, _FLASH_PREFILL_FAILED
    if _FLASH_PREFILL_KERNEL is not None:
        return _FLASH_PREFILL_KERNEL
    if _FLASH_PREFILL_FAILED:
        return None
    try:
        _FLASH_PREFILL_KERNEL = mx.fast.metal_kernel(
            name="dspark_flash_prefill_d256_ds4_bk32",
            input_names=["q", "k", "v", "scale"],
            output_names=["out"],
            source=_FLASH_PREFILL_DS4_BK32_SRC,
            ensure_row_contiguous=False,
        )
    except Exception:  # noqa: BLE001 — fall back to chunked prefill_sdpa
        _FLASH_PREFILL_FAILED = True
        return None
    return _FLASH_PREFILL_KERNEL


def flash_prefill_eligible(q, k, v) -> bool:
    """True when the zero-transient fused Metal FlashAttention kernel handles ``(q, k, v)``."""
    if not FLASH_PREFILL_ENABLED:
        return False
    try:
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return False
    except Exception:  # noqa: BLE001
        return False
    if _get_flash_prefill_kernel() is None:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (mx.bfloat16, mx.float16):
        return False
    if int(q.shape[3]) != 256 or int(k.shape[3]) != 256 or int(v.shape[3]) != 256:
        return False
    hq, hk = int(q.shape[1]), int(k.shape[1])
    if hk <= 0 or hq % hk != 0 or int(v.shape[1]) != hk:
        return False
    q_len, kv_len = int(q.shape[2]), int(k.shape[2])
    if int(v.shape[2]) != kv_len:
        return False
    return kv_len > q_len >= 8 and kv_len >= 32


def flash_prefill_sdpa(q, k, v, *, scale: float) -> mx.array:
    """Single-pass causal FlashAttention for wide ``head_dim=256`` prefill (0 MB score DRAM).

    Uses ``DS=4`` (64 dims/simdgroup) and ``BK=32`` unmasked tiles with a ``BK=16`` causal
    diagonal tail. Accepts strided ``KVCache`` K/V views zero-copy.
    """
    kern = _get_flash_prefill_kernel()
    if kern is None:
        raise RuntimeError("Metal flash prefill kernel unavailable")
    B, Hq, q_len, D = (int(x) for x in q.shape)
    Hk = int(k.shape[1])
    gqa = Hq // Hk
    nsg = 8 if (gqa >= 2 and gqa % 2 == 0) else 4
    gqa_per_tg = nsg // 4
    pad = (-q_len) % 8
    qp = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)]) if pad else q
    qp = mx.contiguous(qp)
    q_pad = int(qp.shape[2])
    nblk_q = q_pad // 8
    nblk_h = Hk * (gqa // gqa_per_tg)
    (out,) = kern(
        inputs=[qp, k, v, mx.array([scale], dtype=mx.float32)],
        template=[
            ("T", q.dtype), ("DH", D), ("HQ", Hq), ("GQA", gqa),
            ("NSG", nsg), ("QL_ORIG", q_len), ("QL_PAD", q_pad),
        ],
        grid=(nblk_q * 32 * nsg, nblk_h, B),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(B, Hq, q_pad, D)],
        output_dtypes=[q.dtype],
    )
    return out[:, :, :q_len, :] if pad else out


def prefill_sdpa(q, k, v, *, scale, mask="causal", block_size: int = 64, _orig=None):
    """Causal prefill SDPA: fused zero-transient Metal FlashAttention when eligible, else
    ``block_size``-row Q slicing with 1-deep pipelining.

    MLX 0.33.0 drops out of Flash SDPA for ``head_dim=256`` whenever ``kv_len > q_len``,
    materializing the full FP32 ``[B, Hq, q_len, kv_len]`` score matrix (+4-8 GB peak at
    15k-25k context). On Apple Silicon Metal GPU with ``head_dim=256`` BF16/FP16 inputs,
    :func:`flash_prefill_sdpa` computes the causal attention in a single online-softmax pass
    with zero transient score memory (max diff <= 1e-4 vs BF16 reference).
    """
    if _orig is None and mask == "causal" and flash_prefill_eligible(q, k, v):
        return flash_prefill_sdpa(q, k, v, scale=scale)
    orig = _orig or _ORIG_SDPA
    q_len = int(q.shape[2])
    kv_len = int(k.shape[2])
    prefix = kv_len - q_len
    parts = []
    prev = None
    for s in range(0, q_len, block_size):
        e = min(s + block_size, q_len)
        p = orig(
            q[:, :, s:e, :],
            k[:, :, :prefix + e, :],
            v[:, :, :prefix + e, :],
            scale=scale,
            mask=mask,
        )
        mx.async_eval(p)
        if prev is not None:
            mx.eval(prev)
        parts.append(p)
        prev = p
    if prev is not None:
        mx.eval(prev)
    return mx.concatenate(parts, axis=2)


_PREFILL_ACTIVE = False
_PREFILL_PREV = None


def _is_unwrapped_sdpa(fn) -> bool:
    """True if ``fn`` is mlx's original SDPA or one of mlx_dspark's own decode-only SDPA
    patches wrapping it (so ``flash_prefill_sdpa`` still runs when nested inside
    ``sdpa_split`` / ``multirow_attention``, while user/test monkeypatches stay honored)."""
    if fn is _ORIG_SDPA or fn is _patched_call:
        return True
    mod = getattr(fn, "__module__", "")
    if mod == "mlx_dspark.multirow_attn" and getattr(fn, "__name__", "") == "_patched_call":
        from . import multirow_attn as _mr

        if fn is _mr._patched_call:
            return _is_unwrapped_sdpa(_mr._PREV or _mr._ORIG_SDPA)
    return False


def _make_prefill_patched(prev, block_size: int, min_scores: int):
    def _prefill_patched_call(q, k, v, *, scale, mask=None, sinks=None, **kw):
        if (sinks is None and not kw
                and isinstance(mask, str) and mask == "causal"
                and q.ndim == 4 and k.ndim == 4 and v.ndim == 4):
            q_len = int(q.shape[2])
            kv_len = int(k.shape[2])
            if (kv_len > q_len > block_size
                    and int(q.shape[1]) * q_len * kv_len >= min_scores):
                use_flash = _is_unwrapped_sdpa(prev) and flash_prefill_eligible(q, k, v)
                return prefill_sdpa(
                    q, k, v, scale=scale, mask=mask, block_size=block_size,
                    _orig=None if use_flash else prev,
                )
        return prev(q, k, v, scale=scale, mask=mask, sinks=sinks, **kw)
    return _prefill_patched_call


@contextlib.contextmanager
def prefill_sdpa_chunked(block_size: int = 64, min_scores: int = 64_000_000):
    """Route wide causal ``kv_len > q_len`` prefill SDPA calls through :func:`prefill_sdpa`.

    Only fires when ``Hq * q_len * kv_len >= min_scores`` (default 64M ≈ 256 MB FP32 scores),
    so small unit tests and cold ``kv_len == q_len`` chunks pass straight through unchanged.
    """
    global _PREFILL_ACTIVE, _PREFILL_PREV
    if _PREFILL_ACTIVE:
        yield
        return
    prev = mx.fast.scaled_dot_product_attention
    _PREFILL_ACTIVE = True
    _PREFILL_PREV = prev
    mx.fast.scaled_dot_product_attention = _make_prefill_patched(prev, block_size, min_scores)
    try:
        yield
    finally:
        mx.fast.scaled_dot_product_attention = prev
        _PREFILL_ACTIVE = False
        _PREFILL_PREV = None
