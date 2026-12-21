"""Generate six editorial PDF/SVG figures for the Ornith-1.5-9B M4 optimization report.

Run via:
  uv run --no-project --with matplotlib -- python generate_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

TOOLKIT_FONTS = Path("/Users/shiven/.claude/skills/next-chapter/toolkit/pandoc/fonts")
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Register only allowlisted fonts bundled with next-chapter (riso palette).
for font_file in [
    "Newsreader-Text-Regular.ttf",
    "Newsreader-Text-SemiBold.ttf",
    "Newsreader-Text-Italic.ttf",
    "JetBrainsMono-Regular.ttf",
]:
    font_manager.fontManager.addfont(str(TOOLKIT_FONTS / font_file))

plt.rcParams.update({
    "font.family": "Newsreader 16pt",
    "font.size": 9.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4A4640",
    "axes.linewidth": 0.8,
    "axes.facecolor": "#22211F",
    "figure.facecolor": "#22211F",
    "savefig.facecolor": "#22211F",
    "text.color": "#E6E1D6",
    "axes.labelcolor": "#E6E1D6",
    "xtick.color": "#ACA69A",
    "ytick.color": "#ACA69A",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "grid.color": "#4A4640",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.65,
})

# Warm charcoal stone inks (matching charcoal riso palette).
PAGE = "#22211F"
TINT = "#2B2A27"
INK = "#E6E1D6"
MUTED = "#ACA69A"
PINE = "#7DC4A4"
TERRA = "#E88D67"
APRICOT = "#DFA474"
RULE = "#4A4640"
OLD_BAR = "#767067"
MONO = {"fontfamily": "JetBrains Mono", "fontsize": 8.0}


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


def save_both(fig, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"wrote {stem}.pdf and {stem}.svg")


def fig1_headline_speedups():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.75), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.38, top=0.81)

    # Panel A: Decode before vs after.
    labels = [
        "Short greedy mean",
        "Short sampled mean",
        "Copy-edit sampled",
        "Copy-edit greedy",
        "Live Turn 2 warm",
        "Live short smoke",
    ][::-1]
    old_v = [20.03, 20.17, 21.66, 21.16, 18.4, 19.4][::-1]
    new_v = [48.98, 45.06, 38.32, 33.08, 40.2, 70.6][::-1]
    gains = ["2.45x", "2.23x", "1.77x", "1.56x", "2.18x", "3.64x"][::-1]

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y - h / 2, old_v, height=h, color=OLD_BAR, label="Previous (lookup, 8-bit KV, 12 shapes)")
    ax1.barh(y + h / 2, new_v, height=h, color=PINE, label="Default (4-bit DFlash, BF16 KV, 68 shapes)")
    for i, (ov, nv, g) in enumerate(zip(old_v, new_v, gains)):
        ax1.text(nv + 1.2, i + h / 2, f"{nv:.1f} ({g})", va="center", ha="left", color=PINE, fontweight="semibold", fontsize=8.0)
        ax1.text(ov + 1.2, i - h / 2, f"{ov:.1f}", va="center", ha="left", color=MUTED, fontsize=7.6)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.set_xlim(0, 88)
    ax1.set_xlabel("Decode throughput (tokens per second)")
    ax1.set_title("A. Decode throughput across six workloads", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax1, grid_axis="x")
    handles, legend_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.31, 0.965),
        ncol=2,
        frameon=True,
        facecolor=TINT,
        edgecolor=RULE,
        fontsize=7.6,
    )

    # Panel B: Cold 7,493-token prefill progression (lower is faster).
    p_labels = [
        "Legacy dspark\n(6.6 GB drafter)",
        "GPU BF16 ref\n(ref logits)",
        "GPU lookup\n(no drafter)",
        "v1 ANE+GPU\n(12 shapes, kv8)",
        "Default stack\n(68 shapes, BF16)",
    ][::-1]
    p_secs = [46.33, 44.59, 39.35, 25.63, 16.71][::-1]
    p_colors = [OLD_BAR, OLD_BAR, OLD_BAR, APRICOT, PINE][::-1]
    p_notes = ["46.33 s", "44.59 s", "39.35 s", "25.63 s (1.74x)", "16.71 s (2.67x vs GPU)"][::-1]

    py = np.arange(len(p_labels))
    ax2.barh(py, p_secs, height=0.58, color=p_colors, edgecolor=RULE, linewidth=0.5)
    for i, (s, note) in enumerate(zip(p_secs, p_notes)):
        col = PINE if i == 0 else INK
        ax2.text(s + 0.9, i, note, va="center", ha="left", color=col, fontweight="semibold" if i == 0 else "normal", fontsize=8.0)

    ax2.set_yticks(py)
    ax2.set_yticklabels(p_labels, fontsize=8.4)
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("Cold prefill time (seconds, lower is faster)")
    ax2.set_title("B. Cold 7,493-token prefill progression", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax2, grid_axis="x")

    save_both(fig, "fig1_headline_speedups")


def fig2_kv_cache_latency():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.45), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    ctx = np.array([512, 8192, 16384, 28000])
    ctx_k = ctx / 1000.0

    m8_kv8 = [69.9, 87.2, 105.3, 129.0]
    m8_bf16 = [66.6, 81.4, 89.4, 118.1]
    m8_mra = [66.6, 68.9, 73.3, 79.5]

    ax1.plot(ctx_k, m8_kv8, marker="s", linewidth=2.0, markersize=5.5, color=TERRA, label="8-bit KV (QuantizedKVCache)")
    ax1.plot(ctx_k, m8_bf16, marker="^", linewidth=1.8, markersize=5.5, linestyle="--", color=APRICOT, label="BF16 KV (stock SDPA)")
    ax1.plot(ctx_k, m8_mra, marker="o", linewidth=2.2, markersize=6.0, color=PINE, label="BF16 KV with multirow_attn")

    ax1.annotate("27% faster", xy=(8.192, 68.9), xytext=(6.2, 57.5),
                 arrowprops=dict(arrowstyle="->", color=PINE, lw=0.8), fontsize=7.8, color=PINE, fontweight="semibold")
    ax1.annotate("44% faster", xy=(16.384, 73.3), xytext=(13.6, 59.0),
                 arrowprops=dict(arrowstyle="->", color=PINE, lw=0.8), fontsize=7.8, color=PINE, fontweight="semibold")
    ax1.annotate("62% faster", xy=(28.0, 79.5), xytext=(22.0, 62.5),
                 arrowprops=dict(arrowstyle="->", color=PINE, lw=0.8), fontsize=7.8, color=PINE, fontweight="semibold")

    for x, y in zip(ctx_k, m8_kv8):
        ax1.text(x, y + 3.2, f"{y:.1f}", ha="center", va="bottom", fontsize=7.4, color=TERRA)

    ax1.set_xticks(ctx_k)
    ax1.set_xticklabels(["0.5k", "8k", "16k", "28k"])
    ax1.set_ylim(50, 145)
    ax1.set_xlabel("Cached context length (tokens)")
    ax1.set_ylabel("M=8 verify step latency (ms)")
    ax1.set_title("A. Speculative verify latency (M=8)", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax1)
    ax1.legend(loc="upper left", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.8)

    # Panel B: Active memory & M=1 latency delta.
    mem_kv8 = [5.11, 5.25, 5.39, 5.60]
    mem_bf16 = [5.12, 5.37, 5.64, 6.03]
    m1_kv8 = [53.6, 55.2, 66.9, 76.7]
    m1_mra = [53.8, 52.7, 53.6, 64.8]

    x = np.arange(len(ctx_k))
    w = 0.35
    ax2.bar(x - w / 2, m1_kv8, width=w, color=TERRA, alpha=0.9, label="8-bit KV, M=1 (ms)")
    ax2.bar(x + w / 2, m1_mra, width=w, color=PINE, label="BF16 multirow_attn, M=1 (ms)")
    for i, (v8, vb, g8, gb) in enumerate(zip(m1_kv8, m1_mra, mem_kv8, mem_bf16)):
        ax2.text(i - w / 2, v8 + 1.2, f"{v8:.1f}", ha="center", va="bottom", fontsize=7.2, color=TERRA)
        ax2.text(i + w / 2, vb + 1.2, f"{vb:.1f}", ha="center", va="bottom", fontsize=7.2, color=PINE)
        diff_mb = int(round((gb - g8) * 1024))
        ax2.text(i, 42.5, f"+{diff_mb} MB" if diff_mb > 0 else f"{diff_mb} MB",
                 ha="center", va="center", fontsize=7.2, color=MUTED,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=TINT, edgecolor=RULE, lw=0.5))

    ax2.set_xticks(x)
    ax2.set_xticklabels(["0.5k", "8k", "16k", "28k"])
    ax2.set_ylim(38, 88)
    ax2.set_xlabel("Cached context length (RAM delta in BF16 shown below)")
    ax2.set_ylabel("Single-token decode latency (ms)")
    ax2.set_title("B. Single-token decode and BF16 RAM cost", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.8)

    save_both(fig, "fig2_kv_cache_latency")


def fig3_dflash_cap_cliff():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.45), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    caps = [4, 5, 6, 7, 8, 10, 12, 15]
    q4_chat = [28.0, 28.5, 28.8, 28.8, 20.3, 19.8, 19.2, 17.8]
    q4_code = [36.1, 37.5, 38.4, 40.4, 32.3, 30.2, 27.3, 26.7]
    q4_math = [44.5, 54.2, 50.1, 57.5, 43.5, 43.0, 45.1, 43.4]
    q4_mean = [36.2, 40.1, 39.1, 42.2, 32.0, 31.0, 30.6, 29.3]
    q8_mean = [26.5, 27.8, 29.7, 32.5, 25.6, 26.5, 27.4, 26.8]

    ax1.axvspan(7.5, 15.6, color=TERRA, alpha=0.07, zorder=0)
    ax1.axvline(7.5, color=TERRA, linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(7.72, 58.6, "MLX M=9\nqmm cliff", fontsize=7.6, color=TERRA, va="top", ha="left", fontweight="semibold")

    ax1.plot(caps, q4_math, marker=".", linewidth=1.1, alpha=0.65, color=PINE, linestyle="--", label="4-bit math")
    ax1.plot(caps, q4_code, marker=".", linewidth=1.1, alpha=0.65, color=APRICOT, linestyle="--", label="4-bit code")
    ax1.plot(caps, q4_chat, marker=".", linewidth=1.1, alpha=0.65, color=MUTED, linestyle="--", label="4-bit chat")
    ax1.plot(caps, q4_mean, marker="o", linewidth=2.3, markersize=6.0, color=PINE, label="4-bit mean (5.77 GB)")
    ax1.plot(caps, q8_mean, marker="s", linewidth=2.0, markersize=5.2, color=TERRA, label="8-bit mean (7.80 GB)")

    ax1.annotate("42.2 tok/s\n(cap=7 chosen)", xy=(7, 42.2), xytext=(9.6, 38.0),
                 arrowprops=dict(arrowstyle="->", color=PINE, lw=0.8), fontsize=7.6, color=PINE, fontweight="semibold")

    ax1.set_xticks(caps)
    ax1.set_ylim(6, 63)
    ax1.set_xlim(3.5, 15.6)
    ax1.set_xlabel("DFlash draft cap (verified rows equals cap + 1)")
    ax1.set_ylabel("Decode throughput (tokens per second)")
    ax1.set_title("A. DFlash cap and quantization ablation", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax1)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.2)

    # Panel B: Stacked draft + verify round time across context depth (thermal=0).
    ctx_labels = ["512 tok", "7,493 tok", "16,384 tok"]
    draft_ms = np.array([22.06, 24.53, 23.95])
    verify_ms = np.array([65.74, 65.09, 69.42])
    totals = draft_ms + verify_ms

    bx = np.arange(len(ctx_labels))
    ax2.bar(bx, draft_ms, width=0.52, color=APRICOT, label="DFlash draft step (ms)")
    ax2.bar(bx, verify_ms, width=0.52, bottom=draft_ms, color=PINE, label="Target M=8 verify step (ms)")
    for i, (d, v, tot) in enumerate(zip(draft_ms, verify_ms, totals)):
        ax2.text(i, d / 2, f"{d:.1f}", ha="center", va="center", fontsize=7.8, color=PAGE, fontweight="semibold")
        ax2.text(i, d + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=7.8, color=PAGE, fontweight="semibold")
        ax2.text(i, tot + 2.0, f"{tot:.2f} ms", ha="center", va="bottom", fontsize=8.2, color=INK, fontweight="semibold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(ctx_labels)
    ax2.set_ylim(0, 114)
    ax2.set_xlabel("Context length (cool thermal state 0, BF16 KV)")
    ax2.set_ylabel("Round latency (ms per draft plus verify)")
    ax2.set_title("B. Flat round latency across depth", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.8)

    save_both(fig, "fig3_dflash_cap_cliff")


def fig4_ane_mlp_tflops():
    fig, ax = plt.subplots(figsize=(10.5, 4.35))

    kept_m = [1024, 1280, 1408, 1792, 2048, 2560, 3072, 3200, 4096]
    kept_tf = [6.17, 6.57, 6.63, 7.02, 7.15, 7.48, 7.64, 7.57, 7.79]
    kept_ms = [50.10, 58.82, 64.09, 77.10, 86.54, 103.38, 121.51, 127.72, 158.72]

    cliff_m = [1536, 3584]
    cliff_tf = [6.36, 6.00]
    cliff_ms = [72.90, 180.39]

    ax.axhline(2.80, color=OLD_BAR, linestyle=":", linewidth=1.3, label="8-core M4 GPU MLX baseline (2.80 TFLOPs)")
    ax.axhline(5.86, color=APRICOT, linestyle="--", linewidth=1.3, label="v1 ANE K-split matmul (5.86 TFLOPs at 1,408 rows)")

    ax.plot(kept_m, kept_tf, marker="o", linewidth=2.3, markersize=6.8, color=PINE, label="Fused ane_mlp_fp16 kept buckets (tile=2048)")
    ax.scatter(cliff_m, cliff_tf, marker="X", s=115, color=TERRA, zorder=5, label="Excluded ANE tiling cliffs (1536 and 3584 rows)")

    for m, tf, ms in zip(kept_m, kept_tf, kept_ms):
        if m == 1280:
            dy, va = -0.19, "top"
            extra = {"bbox": dict(facecolor=PAGE, edgecolor="none", pad=0.5)}
        elif m == 3200:
            dy, va = -0.34, "top"
            extra = {}
        else:
            dy, va = 0.22, "bottom"
            extra = {}
        ax.text(m, tf + dy, f"{tf:.2f} TF\n({ms:.0f} ms)", ha="center", va=va, fontsize=7.0, color=PINE if m != 4096 else INK, fontweight="semibold" if m == 4096 else "normal", **extra)

    ax.annotate("6.36 TF (72.9 ms)\nomitted", xy=(1536, 6.36), xytext=(1536, 4.95),
                arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.9), ha="center", fontsize=7.3, color=TERRA, fontweight="semibold")
    ax.annotate("6.00 TF (180.4 ms)\nomitted", xy=(3584, 6.00), xytext=(3584, 4.65),
                arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.9), ha="center", fontsize=7.3, color=TERRA, fontweight="semibold")

    ax.set_xticks(sorted(kept_m + cliff_m))
    ax.set_xticklabels([str(v) for v in sorted(kept_m + cliff_m)], fontsize=7.8, rotation=0)
    ax.set_xlim(840, 4280)
    ax.set_ylim(2.2, 8.75)
    ax.set_xlabel("Prefill chunk rows M (hidden 4,096, intermediate 12,288, FP16 on 16-core ANE)")
    ax.set_ylabel("Effective throughput (TFLOPs)")
    ax.set_title("Fused SwiGLU MLP throughput on the M4 ANE across row buckets", loc="left", fontsize=10.5, fontweight="semibold", pad=10)
    clean_ax(ax)
    ax.legend(loc="lower right", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.8)

    save_both(fig, "fig4_ane_mlp_tflops")


def fig5_sdpa_and_deq4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.25), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.32)

    s_labels = [
        "GPU single causal",
        "GPU split1024",
        "GPU split512",
        "GPU split256",
        "Hybrid 8Q GPU +\n8Q ANE SDPA",
    ][::-1]
    s_ms = [276.08, 220.66, 209.96, 204.16, 164.21][::-1]
    s_colors = [OLD_BAR, OLD_BAR, APRICOT, APRICOT, PINE][::-1]
    sy = np.arange(len(s_labels))

    ax1.barh(sy, s_ms, height=0.58, color=s_colors, edgecolor=RULE, linewidth=0.5)
    for i, val in enumerate(s_ms):
        extra = f"  ({val*8/1000:.2f} s x 8)"
        ax1.text(val + 4.0, i, f"{val:.1f} ms{extra}", va="center", ha="left",
                 color=PINE if i == 0 else INK, fontweight="semibold" if i == 0 else "normal", fontsize=7.8)
    ax1.set_yticks(sy)
    ax1.set_yticklabels(s_labels, fontsize=8.4)
    ax1.set_xlim(0, 385)
    ax1.set_xlabel("Latency per layer at q=3,746, kv=7,493 (ms, lower is faster)")
    ax1.set_title("A. Causal prefill SDPA (8 full-attention layers)", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax1, grid_axis="x")

    # Panel B: fast_deq4_fp16 vs mx.dequantize.
    d_labels = ["mx.dequantize\n(stock MLX)", "fast_deq4_fp16\n(uint4 Metal)"]
    d_ms = [3.69, 1.70]
    d_bw = ["34.9 GB/s", "75.8 GB/s (2.17x)"]
    dx = np.arange(len(d_labels))

    ax2.bar(dx, d_ms, width=0.46, color=[OLD_BAR, PINE], edgecolor=RULE, linewidth=0.5)
    for i, (ms, bw) in enumerate(zip(d_ms, d_bw)):
        ax2.text(i, ms + 0.12, f"{ms:.2f} ms\n{bw}", ha="center", va="bottom",
                 color=PINE if i == 1 else MUTED, fontweight="semibold" if i == 1 else "normal", fontsize=8.2)
    ax2.set_xticks(dx)
    ax2.set_xticklabels(d_labels, fontsize=8.6)
    ax2.set_ylim(0, 4.65)
    ax2.set_ylabel("Dequantization latency (ms, lower is faster)")
    ax2.set_title("B. FP16 weight dequantization (4-bit g=64)", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax2)

    save_both(fig, "fig5_sdpa_and_deq4")


def fig6_memory_and_live():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1.1]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: 16 GB RAM budget across configurations.
    configs = ["Legacy\ndspark 6.6G", "GPU\nlookup", "v1 ANE+GPU\n(kv8)", "Default\nDFlash+ANE"]
    startup_gb = [13.48, 5.14, 4.69, 5.77]
    peak_gb = [13.48, 8.02, 6.61, 7.83]

    x = np.arange(len(configs))
    w = 0.35
    ax1.axhline(12.71, color=TERRA, linestyle="--", linewidth=1.3, label="Metal recommended working set (12.71 GB)")
    ax1.bar(x - w / 2, startup_gb, width=w, color=APRICOT, label="Startup active RAM (GB)")
    ax1.bar(x + w / 2, peak_gb, width=w, color=PINE, label="Offline two-turn peak RAM (GB)")
    for i, (s, p) in enumerate(zip(startup_gb, peak_gb)):
        if i == 0:
            ax1.text(i - w / 2 - 0.05, s + 0.25, f"{s:.2f}", ha="center", va="bottom", fontsize=7.0, color=INK)
            ax1.text(i + w / 2 + 0.05, p + 0.25, f"{p:.2f}", ha="center", va="bottom", fontsize=7.0, color=TERRA if p > 12.71 else PINE, fontweight="semibold")
        else:
            ax1.text(i - w / 2, s + 0.25, f"{s:.2f}", ha="center", va="bottom", fontsize=7.4, color=INK)
            ax1.text(i + w / 2, p + 0.25, f"{p:.2f}", ha="center", va="bottom", fontsize=7.4, color=TERRA if p > 12.71 else PINE, fontweight="semibold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.2)
    ax1.set_ylim(0, 16.0)
    ax1.set_ylabel("Unified memory on 16 GB MacBook Air (GB)")
    ax1.set_title("A. Memory footprint vs Metal limit", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.2)

    # Panel B: Live HTTP server comparison from server.log.
    req_labels = ["Short smoke\n(48 out)", "Reasoning\n(160 out)", "Coding cold\ndecode", "Coding warm\nTurn 2"]
    live_old = [19.4, 19.4, 18.3, 18.4]
    live_new = [70.2, 34.7, 34.0, 40.2]
    live_gains = ["3.62x", "1.79x", "1.86x", "2.18x"]

    lx = np.arange(len(req_labels))
    ax2.bar(lx - w / 2, live_old, width=w, color=OLD_BAR, label="Old live worker (lookup)")
    ax2.bar(lx + w / 2, live_new, width=w, color=PINE, label="New live worker (4-bit DFlash)")
    for i, (ov, nv, g) in enumerate(zip(live_old, live_new, live_gains)):
        ax2.text(i - w / 2, ov + 1.3, f"{ov:.1f}", ha="center", va="bottom", fontsize=7.3, color=MUTED)
        ax2.text(i + w / 2, nv + 1.3, f"{nv:.1f}\n({g})", ha="center", va="bottom", fontsize=7.4, color=PINE, fontweight="semibold")

    ax2.set_xticks(lx)
    ax2.set_xticklabels(req_labels, fontsize=8.2)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("Measured decode speed (tokens per second)")
    ax2.set_title("B. Live server.log decode before and after", loc="left", fontsize=10.2, fontweight="semibold", pad=10)
    clean_ax(ax2)
    ax2.legend(loc="upper right", frameon=True, facecolor=TINT, edgecolor=RULE, fontsize=7.4)

    save_both(fig, "fig6_memory_and_live")


if __name__ == "__main__":
    fig1_headline_speedups()
    fig2_kv_cache_latency()
    fig3_dflash_cap_cliff()
    fig4_ane_mlp_tflops()
    fig5_sdpa_and_deq4()
    fig6_memory_and_live()
