"""Generate Metal library for single-primitive MegaMoESConvOp v3:
  - Mask-aware compact route + sort + run descriptors for rows 1..16 (zero-sync GPU D-cut)
  - Pipelined up_proj -> gate_proj (no inter-dispatch barrier) + active-route softcapped SwiGLU
  - Fixed-grid down_proj + mask-aware combine_routes + mlp_sconv + residual (chain & tree, rows 1..16)
"""

import sys
from hashlib import sha256
from pathlib import Path

from mlx_dspark import inkling_kernels as K

source = [
    "#include <metal_stdlib>\nusing namespace metal;\nusing float16_t = half;\n",
    K._HEADER,
]

# 1. Compact mask-aware route kernels for rows 1..16
#    rows 1..8:  1 threadgroup of rows * 128 threads (1 expert/thread)
#    rows 9..16: 1 threadgroup of rows * 64 threads  (2 experts/thread, <= 1024 threads/TG)
#    Writes count[0] = unique active experts, count[1] = active route count (for SwiGLU skip).
for rows in range(1, 17):
    name = f"turbo_route_{rows}"
    if rows <= 8:
        source.append(f"""kernel void {name}(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* eids [[buffer(2)]],
    device int* src [[buffer(3)]],
    device int* order [[buffer(4)]],
    device float* wts [[buffer(5)]],
    device uint* runs [[buffer(6)]],
    device uint* count [[buffer(7)]],
    device const uchar* row_mask [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
    constexpr int E = 128;
    constexpr int TOPK = 8;
    constexpr int NR = {rows};
    constexpr int R = NR * TOPK;
    const uint t = thread_position_in_threadgroup.x;
    const uint row = t / E;
    const uint e = t % E;
    const bool row_act = (row_mask[row] != 0);
    threadgroup float tg_key[NR * E];
    threadgroup float tg_score[R];
    threadgroup int tg_expert[R], sorted[R];
    float score = 0.0f;
    float key = 0.0f;
    if (row_act) {{
        const float logit = logits[t];
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(logit)));
        score = (logit < 0.0f) ? y : (1.0f - y);
        const float biased = score + bias[e];
        key = -biased;
    }}
    tg_key[t] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_act) {{
        const bool kn = metal::isnan(key);
        int rank = 0;
        for (int j = 0; j < E; ++j) {{
            const float other = tg_key[row * E + j];
            const bool on = metal::isnan(other);
            const bool before = (kn | on) ? ((!on) & kn) : (other < key);
            const bool after = (kn | on) ? ((!kn) & on) : (key < other);
            rank += (before || (!after && uint(j) < e)) ? 1 : 0;
        }}
        if (rank < TOPK) {{
            tg_expert[row * TOPK + rank] = int(e);
            tg_score[row * TOPK + rank] = score;
        }}
    }} else if (e < uint(TOPK)) {{
        tg_expert[row * TOPK + e] = E + 1;
        tg_score[row * TOPK + e] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(R)) {{
        const uint rrow = t / TOPK;
        if (row_mask[rrow] != 0) {{
            float total = 0.0f;
            for (int j = 0; j < TOPK; ++j) total = tg_score[rrow * TOPK + j] + total;
            const float denom = total + 1e-20f;
            const float share = tg_score[t] / denom;
            wts[t] = share * 8.0f;
        }} else {{
            wts[t] = 0.0f;
        }}
        const int mine = tg_expert[t];
        int pos = 0;
        for (int r = 0; r < R; ++r) {{
            const int other = tg_expert[r];
            pos += (other < mine || (other == mine && uint(r) < t)) ? 1 : 0;
        }}
        sorted[pos] = mine;
        eids[pos] = mine;
        src[pos] = int(rrow);
        order[pos] = int(t);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {{
        uint u = 0;
        uint active_r = 0;
        for (uint first = 0; first < R; ) {{
            if (sorted[first] >= E) break;
            uint end = first + 1;
            while (end < R && sorted[end] == sorted[first]) ++end;
            runs[3 * u] = uint(sorted[first]);
            runs[3 * u + 1] = first;
            runs[3 * u + 2] = end - first;
            ++u;
            active_r = end;
            first = end;
        }}
        count[0] = u;
        count[1] = active_r;
    }}
}}""")
    else:
        source.append(f"""kernel void {name}(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* eids [[buffer(2)]],
    device int* src [[buffer(3)]],
    device int* order [[buffer(4)]],
    device float* wts [[buffer(5)]],
    device uint* runs [[buffer(6)]],
    device uint* count [[buffer(7)]],
    device const uchar* row_mask [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
    constexpr int E = 128;
    constexpr int TOPK = 8;
    constexpr int NR = {rows};
    constexpr int R = NR * TOPK;
    const uint t = thread_position_in_threadgroup.x;
    const uint row = t / 64u;
    const uint e0 = t % 64u;
    const uint e1 = e0 + 64u;
    const bool row_act = (row_mask[row] != 0);
    threadgroup float tg_key[NR * E];
    threadgroup float tg_score[R];
    threadgroup int tg_expert[R], sorted[R];
    float score0 = 0.0f, key0 = 0.0f;
    float score1 = 0.0f, key1 = 0.0f;
    if (row_act) {{
        const float l0 = logits[row * E + e0];
        const float y0 = 1.0f / (1.0f + metal::precise::exp(metal::abs(l0)));
        score0 = (l0 < 0.0f) ? y0 : (1.0f - y0);
        key0 = -(score0 + bias[e0]);
        const float l1 = logits[row * E + e1];
        const float y1 = 1.0f / (1.0f + metal::precise::exp(metal::abs(l1)));
        score1 = (l1 < 0.0f) ? y1 : (1.0f - y1);
        key1 = -(score1 + bias[e1]);
    }}
    tg_key[row * E + e0] = key0;
    tg_key[row * E + e1] = key1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_act) {{
        const bool kn0 = metal::isnan(key0);
        const bool kn1 = metal::isnan(key1);
        int rank0 = 0, rank1 = 0;
        for (int j = 0; j < E; ++j) {{
            const float other = tg_key[row * E + j];
            const bool on = metal::isnan(other);
            const bool b0 = (kn0 | on) ? ((!on) & kn0) : (other < key0);
            const bool a0 = (kn0 | on) ? ((!kn0) & on) : (key0 < other);
            rank0 += (b0 || (!a0 && uint(j) < e0)) ? 1 : 0;
            const bool b1 = (kn1 | on) ? ((!on) & kn1) : (other < key1);
            const bool a1 = (kn1 | on) ? ((!kn1) & on) : (key1 < other);
            rank1 += (b1 || (!a1 && uint(j) < e1)) ? 1 : 0;
        }}
        if (rank0 < TOPK) {{
            tg_expert[row * TOPK + rank0] = int(e0);
            tg_score[row * TOPK + rank0] = score0;
        }}
        if (rank1 < TOPK) {{
            tg_expert[row * TOPK + rank1] = int(e1);
            tg_score[row * TOPK + rank1] = score1;
        }}
    }} else if (e0 < uint(TOPK)) {{
        tg_expert[row * TOPK + e0] = E + 1;
        tg_score[row * TOPK + e0] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(R)) {{
        const uint rrow = t / TOPK;
        if (row_mask[rrow] != 0) {{
            float total = 0.0f;
            for (int j = 0; j < TOPK; ++j) total = tg_score[rrow * TOPK + j] + total;
            const float denom = total + 1e-20f;
            const float share = tg_score[t] / denom;
            wts[t] = share * 8.0f;
        }} else {{
            wts[t] = 0.0f;
        }}
        const int mine = tg_expert[t];
        int pos = 0;
        for (int r = 0; r < R; ++r) {{
            const int other = tg_expert[r];
            pos += (other < mine || (other == mine && uint(r) < t)) ? 1 : 0;
        }}
        sorted[pos] = mine;
        eids[pos] = mine;
        src[pos] = int(rrow);
        order[pos] = int(t);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {{
        uint u = 0;
        uint active_r = 0;
        for (uint first = 0; first < R; ) {{
            if (sorted[first] >= E) break;
            uint end = first + 1;
            while (end < R && sorted[end] == sorted[first]) ++end;
            runs[3 * u] = uint(sorted[first]);
            runs[3 * u + 1] = first;
            runs[3 * u + 2] = end - first;
            ++u;
            active_r = end;
            first = end;
        }}
        count[0] = u;
        count[1] = active_r;
    }}
}}""")

# 2. Compact fixed-grid expert projection kernels (bits in (4, 8), N in (1152, 2304))
for bits, gs in ((4, 16), (8, 32)):
    for ki, n in ((2304, 1152), (1152, 2304)):
        name = f"turbo_proj_{bits}_{n}"
        body = K._SOURCE_RUN
        body = body.replace("const int R = int(eids_shape[0]);", "")
        body = body.replace("const int K = x_shape[x_ndim - 1];", "")
        lo = body.index("const int expert")
        hi = body.index("const int out_row", lo)
        body = (
            body[:lo]
            + """for (uint u = first; u < count[0]; u += groups.z) {
            const int expert = int(runs[3 * u]);
            const int first = int(runs[3 * u + 1]);
            const int end = first + int(runs[3 * u + 2]);
        """
            + body[hi:]
            + "\n}"
        )
        source.append(f"""kernel void {name}(
            device const bfloat* x [[buffer(0)]],
            device const uint* w [[buffer(1)]],
            device const uchar* s [[buffer(2)]],
            device const float* g [[buffer(3)]],
            device const int* eids [[buffer(4)]],
            device const int* src [[buffer(5)]],
            device const int* dst [[buffer(6)]],
            device const uint* runs [[buffer(7)]],
            device const uint* count [[buffer(8)]],
            device bfloat* out [[buffer(9)]],
            constant int& R [[buffer(10)]],
            uint3 groups [[threadgroups_per_grid]],
            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {{
            using T = bfloat;
            constexpr int K = {ki}, OUT_N = {n}, BITS = {bits}, GS = {gs};
            constexpr bool FAST = {str(K.fast_variant(bits, ki)).lower()};
            constexpr bool HAS_GS = {str(bits == 4).lower()};
            {body}
        }}""")

# 3. Native Metal softcapped SwiGLU (mask-aware via count[1] = active routes, bit-exact)
source.append(r"""
kernel void turbo_softcapped_swiglu(
    device const bfloat* up [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    device const uint* count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count[1] * 1152u) return;
    const float g = float(gate[i]);
    const float u = float(up[i]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    const float sig = (g < 0.0f) ? y : (1.0f - y);
    const float tg = metal::precise::tanh(g / 4.0f) * 4.0f;
    const float tu = metal::precise::tanh(u / 25.0f);
    out[i] = bfloat(((tg * sig) * tu) * 25.0f);
}
""")

# 4. Fused combine_routes + mlp_sconv + residual (chain and tree, mask-aware, bit-exact)
source.append(r"""
struct SConvParams {
    int L;
    int C;
    float divisor;
    int state_s1;
    int res_s1;
};
""")
for is_tree in (False, True):
    name = "turbo_combine_sconv_tree" if is_tree else "turbo_combine_sconv_chain"
    tap = (
        "int p = int(cidx[t * 4 + j]) - 3;"
        if is_tree
        else "int p = int(t) + j - 3;"
    )
    extra_arg = "device const int* cidx [[buffer(8)]]," if is_tree else ""
    p_idx = 9 if is_tree else 8
    source.append(f"""
kernel void {name}(
    device const bfloat* d [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* weight [[buffer(3)]],
    device const float* res [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device float* window [[buffer(6)]],
    device const uchar* row_mask [[buffer(7)]],
    {extra_arg}
    constant SConvParams& P [[buffer({p_idx})]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {{
    constexpr int TOPK = 8;
    constexpr int W = 4;
    const uint c_local = tid.x;
    const uint t = tid.y;
    const uint c = tgid.x * 32 + c_local;
    const int C = P.C;
    const int L = P.L;
    threadgroup float tg_h[16][32];
    float h_bf = 0.0f;
    const bool act = (int(t) < L) && (row_mask[t] != 0);
    if (int(c) < C && int(t) < L) {{
        if (act) {{
            float acc = 0.0f;
            for (int j = 0; j < TOPK; ++j) {{
                const size_t r = size_t(t) * TOPK + j;
                const float prod = static_cast<float>(d[r * C + c]) * wts[r];
                acc = prod + acc;
            }}
            h_bf = static_cast<float>(static_cast<bfloat>(acc));
        }}
        tg_h[t][c_local] = h_bf;
        window[(W - 1 + t) * C + c] = h_bf;
        if (t == 0) {{
            for (int s = 0; s < W - 1; ++s) {{
                window[s * C + c] = state[size_t(s) * P.state_s1 + c];
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(c) >= C || int(t) >= L) return;
    if (!act) {{
        out[size_t(t) * C + c] = bfloat(res[size_t(t) * P.res_s1 + c]);
        return;
    }}
    float value = 0.0f;
    for (int j = 0; j < W; ++j) {{
        {tap}
        float xv = p < 0
            ? state[size_t(p + W - 1) * P.state_s1 + c]
            : tg_h[p][c_local];
        float w = weight[size_t(c) * W + j];
        value = value + xv * w;
    }}
    float conv = float(bfloat((value + h_bf) / P.divisor));
    conv = conv + res[size_t(t) * P.res_s1 + c];
    out[size_t(t) * C + c] = bfloat(conv);
}}
""")

text = "\n".join(source)
Path(sys.argv[1]).write_text(
    'constexpr char turbo_shader_key[] = "itmoe3_'
    + sha256(text.encode()).hexdigest()[:16]
    + '";\n'
    + 'constexpr char turbo_shader_source[] = R"ITMOE('
    + text
    + ')ITMOE";\n'
)
