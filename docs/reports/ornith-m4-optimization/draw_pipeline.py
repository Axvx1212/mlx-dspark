"""Draw the explicit-layout ANE+GPU co-prefill and DFlash pipeline diagram.

Run via:
  TOOLKIT=/Users/shiven/.claude/skills/next-chapter/toolkit
  PYTHONPATH="$TOOLKIT/scripts" "$TOOLKIT/.venv/bin/python" draw_pipeline.py
"""
from __future__ import annotations

from pathlib import Path

from diagram_graph import Graph, GNode
from diagram_layout import Layout, Place, Route


def main():
    g = Graph()

    g.node(GNode(
        "chunk",
        "Balanced chunk",
        ["Up to 4,096 rows", "warm MLX pool"],
        "commercial",
    ))
    g.node(GNode(
        "ane_mlp",
        "ANE fused MLP",
        ["ane_mlp_fp16", "2,048-wide tiles"],
        "execution",
    ))
    g.node(GNode(
        "ane_proj",
        "ANE overlap",
        ["in_proj_z, q_proj", "ane_frac = 1.0"],
        "execution",
    ))
    g.node(GNode(
        "ane_sdpa",
        "ANE 8Q SDPA",
        ["sdpa_8q2kv_512", "kv up to 8,192"],
        "execution",
    ))

    g.node(GNode(
        "gpu_deq",
        "Metal prefetch",
        ["fast_deq4_fp16", "2.17x dequantize"],
        "asset",
    ))
    g.node(GNode(
        "gpu_tail",
        "GPU 4-bit tail",
        ["native _qmm", "GDN recurrence"],
        "asset",
    ))
    g.node(GNode(
        "gpu_sdpa",
        "GPU 8Q SDPA",
        ["split256 causal", "BF16 KV update"],
        "asset",
    ))

    g.node(GNode(
        "kv_cache",
        "BF16 KV + Spill",
        ["32 KB/tok, 6 slots", "512 MB RAM to SSD"],
        "evidence",
    ))
    g.node(GNode(
        "dflash",
        "4-bit DFlash",
        ["cap=7 (M=8 verify)", "49.0 tok/s mean"],
        "record",
    ))

    g.edge("chunk", "ane_mlp")
    g.edge("chunk", "gpu_deq")
    g.edge("ane_mlp", "ane_proj")
    g.edge("ane_proj", "ane_sdpa")
    g.edge("gpu_deq", "gpu_tail")
    g.edge("gpu_tail", "gpu_sdpa")
    g.edge("ane_sdpa", "kv_cache")
    g.edge("gpu_sdpa", "kv_cache")
    g.edge("kv_cache", "dflash")

    layout = Layout(
        width=820,
        height=240,
        nodes={
            "chunk": Place(66, 120, 108),
            "ane_mlp": Place(216, 62, 118),
            "ane_proj": Place(364, 62, 118),
            "ane_sdpa": Place(512, 62, 118),
            "gpu_deq": Place(216, 178, 118),
            "gpu_tail": Place(364, 178, 118),
            "gpu_sdpa": Place(512, 178, 118),
            "kv_cache": Place(652, 120, 118),
            "dflash": Place(768, 120, 96),
        },
        routes={
            ("chunk", "ane_mlp"): Route("east", "west", via=((138, 120), (138, 62))),
            ("chunk", "gpu_deq"): Route("east", "west", via=((138, 120), (138, 178))),
            ("ane_mlp", "ane_proj"): Route("east", "west"),
            ("ane_proj", "ane_sdpa"): Route("east", "west"),
            ("gpu_deq", "gpu_tail"): Route("east", "west"),
            ("gpu_tail", "gpu_sdpa"): Route("east", "west"),
            ("ane_sdpa", "kv_cache"): Route("east", "north", via=((652, 62),)),
            ("gpu_sdpa", "kv_cache"): Route("east", "south", via=((652, 178),)),
            ("kv_cache", "dflash"): Route("east", "west"),
        },
    )

    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    g.render(
        "fig7_co_prefill_pipeline",
        "ANE and GPU co-prefill pipeline into BF16 KV and 4-bit DFlash decode",
        layout=layout,
        output_dir=out_dir,
    )
    print(f"wrote {out_dir}/fig7_co_prefill_pipeline.pdf and .svg")


if __name__ == "__main__":
    main()
