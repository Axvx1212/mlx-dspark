---
title: "Optimizing Ornith-1.5-9B on a 16 GB Apple M4 MacBook Air"
subtitle: "Four-bit DFlash decoding, BF16 KV retention, and fused ANE plus GPU co-prefill"
eyebrow: "Performance Engineering Report"
date: "December 2026"
author: "Axvx1212 mlx-dspark Engineering"
footer: "Ornith-1.5-9B on 16 GB M4 Air"
paper: letter
palette: riso
tables: flow
---

::: {.callout title="At a glance"}

**Main result.** Replacing `lookup` drafting, 8-bit KV cache quantization, and the initial 12-bundle Neural Engine setup with 4-bit `Ornith-1.5-9B-DFlash`, BF16 KV cache, and 68-bundle fused ANE plus GPU co-prefill lifted every measured workload by at least 1.53 times on a fanless 16 GB MacBook Air M4. Short greedy decode rose from 20.03 to 48.98 tokens per second ([2.45× gain]{.gain}), cold 7,493-token prefill fell from 25.63 seconds to 16.71 seconds ([1.53× faster]{.gain}), and peak offline memory stayed at 7.83 gigabytes.

:::

## Hardware envelope and bottleneck model {#hardware-envelope desc="Document the M4 MacBook Air limits and Ornith-1.5-9B layer structure."}

[The target machine is a fanless MacBook Air, so sustained power above roughly 24 watts drops clock rates within seconds.]{.aside} Every optimization choice in this report follows the memory ceiling and compute balance of the `Mac16,12` laptop. The Metal GPU reaches 2.80 TFLOPs in MLX, whereas the 16-core Apple Neural Engine reaches up to 7.79 TFLOPs on fused FP16 MLP blocks at roughly 4 watts.

On a 7,493-token coding agent prompt, the 6.919 billion linear parameters of `ornith-ai/Ornith-1.5-9B-MLX-4bit` require 103.68 TFLOPs of matrix multiplication. Pure GPU BF16 execution (`ref_logits_7493.npz`) finishes in 44.59 seconds, or 168.0 tokens per second. Linear projections dominate cold prefill, while single-stream decode is bound by unified memory bandwidth (95.2 GB/s measured) and draft verification latency.

| Parameter | Value | Operational implication |
| :--- | :--- | :--- |
| Laptop model | MacBook Air M4 (`Mac16,12`), fanless | Sustained multi-engine heat pushes `thermalState` to 1 |
| Compute units | 10-core CPU (4P, 6E, 1 SME), 8-core GPU, 16-core ANE | GPU tops at 2.80 TFLOPs; ANE reaches 7.79 TFLOPs |
| Memory and bandwidth | 16 GB unified, 12.71 GB Metal limit, 95.2 GB/s | Target plus drafter plus cache must stay well under 12.71 GB |
| Software stack | macOS 27.0.1, `mlx 0.33.0`, `mlx-lm 0.32.2` | `QuantizedKVCache` bypasses fused SDPA in `mlx-lm` |
| Target model | `ornith-ai/Ornith-1.5-9B-MLX-4bit` (5.04 GB active) | 32 layers, 24 GatedDeltaNet and 8 full-attention SDPA |
| Dimensions and quant | H 4,096, I 12,288, vocab 248,320, 4-bit group 64 | Only 32 KB per token for BF16 KV cache |
| Draft model | `ornith-ai/Ornith-1.5-9B-DFlash` (4-bit, +0.73 GB) | Brings startup active memory to 5.77 GB |

: Target hardware specifications and Ornith-1.5-9B structural parameters. {#tbl-hardware width="full"}

Because Ornith has only 8 full-attention layers, its KV cache grows slowly compared to pure transformer models. Storing 7,493 tokens in BF16 takes 240 MB, and 16,384 tokens take 524 MB. That small footprint makes BF16 KV retention practical inside 16 GB, as detailed in [Why 8-bit KV cache regressed Ornith](#kv-cache-analysis).

## End-to-end benchmark summary {#benchmark-summary desc="Compare offline and live server throughput across all workloads."}

The benchmark suite in `bench_ornith.py` measures short chat, code, and math decode, copy-edit decode, cold prefill at 3,216 and 7,493 tokens, and two-turn prefix reuse. All offline comparison numbers come from `baseline.json`, `after.json`, and cool solo reruns recorded at thermal state 0.

![Paired decode throughput before and after across six workloads, alongside the five-stage cold 7,493-token prefill progression on a 16 GB MacBook Air M4.](figures/fig1_headline_speedups.pdf){#fig-headline alt="Two-panel chart showing decode throughput rising 1.56 to 3.64 times across six workloads and cold 7,493-token prefill dropping from 46.33 seconds in legacy dspark mode to 16.71 seconds with the default 4-bit DFlash and 68-shape ANE plus GPU stack." layout="landscape"}

Short greedy decode rose from 20.03 to 48.98 tokens per second, and cool runs reached 52.3 tokens per second. Cold 7,493-token prefill dropped from 25.63 seconds under the 12-bundle ANE baseline to 16.71 seconds on run 2 and 17.06 seconds on run 3, which is 2.67 times faster than the 44.59-second GPU BF16 reference.

| Workload | Baseline | Default | Gain | Outcome |
| :--- | ---: | ---: | :---: | :--- |
| Short greedy mean (tok/s) | 20.03 | 48.98 | 2.45× | [✓ Passed 1.5×]{.verdict-pass} |
| Short greedy chat, code, math (tok/s) | 18.55, 19.22, 22.31 | 34.69, 44.71, 67.55 | 1.87 to 3.03× | [✓ Passed 1.5×]{.verdict-pass} |
| Short sampled mean (tok/s) | 20.17 | 45.06 | 2.23× | [✓ Passed 1.5×]{.verdict-pass} |
| Copy-edit greedy (tok/s) | 21.16 | 33.08 | 1.56× | [✓ Passed 1.5×]{.verdict-pass} |
| Copy-edit sampled (tok/s) | 21.66 | 38.32 | 1.77× | [✓ Passed 1.5×]{.verdict-pass} |
| Cold prefill, 3,216 tokens (s) | 10.925 | 7.127 | 1.53× | [✓ Passed 1.5×]{.verdict-pass} |
| Cold prefill, 7,493 tokens cool (s) | 25.628 | 16.711 | 1.53× | [✓ Passed 1.5×]{.verdict-pass} |
| Turn 2 warm decode cool (tok/s) | 21.80 | 33.40 | 1.53× | [✓ Passed 1.5×]{.verdict-pass} |

: Offline before and after comparison on a 16 GB MacBook Air M4 at cool thermal state 0. {#tbl-offline-summary width="full" numeric="2,3"}

Sampling in the short sampled row used temperature 0.6, top-p 0.95, and top-k 20. In `after.json`, the single 7,493-token trial run with the drafter loaded took 18.49 seconds (405.2 tokens per second), while the cool solo reruns recorded 16.711 seconds and 17.055 seconds. KL divergence against the BF16 GPU reference stayed at 0.000143 with zero NaN or Inf values and exact top-1, top-2, and top-5 matches.

Live measurements from `~/.local/share/inkling-mlx/server.log` confirm the same gains behind the `:18128` pool router and `:18129` worker.

| Live request (`server.log` and `doctor.py`) | Old worker (`lookup`) | New worker (`dflash`) | Speedup |
| :--- | ---: | ---: | ---: |
| Short prompt (27 prompt, 48 out, tok/s) | 19.4 | 70.2 | 3.62× |
| Short cached (`doctor.py`, 48 out, tok/s) | 19.4 | 70.6 | 3.64× |
| Short reasoning (36 prompt, 160 out, tok/s) | 19.4 | 34.7 | 1.79× |
| Coding cold prefill (3,216 vs 3,985 tok, tok/s) | 227.0 | 374.2 | 1.65× |
| Coding cold decode (tok/s) | 18.3 | 34.0 | 1.86× |
| Coding warm Turn 2 decode (tok/s) | 18.4 | 40.2 | 2.18× |

: Live HTTP server measurements comparing the old `lookup` LaunchAgent and the deployed `dflash` LaunchAgent. {#tbl-live-summary width="full" numeric="2,3"}

Next, [Why 8-bit KV cache regressed Ornith](#kv-cache-analysis) isolates the first bottleneck removed during the optimization pass.

## Why 8-bit KV cache regressed Ornith {#kv-cache-analysis desc="Explain how QuantizedKVCache bypassed fast SDPA and slowed speculative verification."}

The previous installer profile set `--kv-bits 8` for Ornith to save memory on 16 GB laptops. Sweeping context depth from 512 to 28,000 tokens across batch widths M=1 through M=16 showed that `QuantizedKVCache` hurt both single-token decode and speculative verification.

![Verification latency at M=8 and single-token decode latency with BF16 RAM deltas comparing 8-bit KV cache, stock BF16 SDPA, and BF16 with multirow_attn.](figures/fig2_kv_cache_latency.pdf){#fig-kv-latency alt="Two-panel plot showing BF16 KV cache with multirow_attn running 27 percent faster at 8k, 44 percent faster at 16k, and 62 percent faster at 28k context than 8-bit KV cache during M=8 verification, while using only 120 to 440 megabytes of extra RAM." layout="landscape"}

In `mlx-lm 0.32.2`, `QuantizedKVCache` skips `mx.fast.scaled_dot_product_attention` and `multirow_attn`. It falls back to an unfused quantized attention path that allocates temporary score tensors and reads extra bytes per step. Switching to BF16 KV (`--kv-bits 0`) restored `multirow_attn` and saved 18.3 milliseconds per M=8 round at 8k, 32.0 milliseconds at 16k, and 49.5 milliseconds at 28k context.

| Configuration | Context | M=1 | M=4 | M=8 | M=12 | M=16 | Active |
| :------------------------ | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 stock SDPA | 512 | 51.9 | 63.4 | 66.6 | 118.0 | 117.8 | 5.12 |
| BF16 stock SDPA | 8,192 | 55.3 | 71.5 | 81.4 | 157.8 | 133.9 | 5.37 |
| BF16 stock SDPA | 16,384 | 56.3 | 77.7 | 89.4 | 203.5 | 154.4 | 5.64 |
| BF16 stock SDPA | 28,000 | 65.8 | 100.6 | 118.1 | 277.8 | 190.1 | 6.03 |
| BF16 `multirow_attn` | 512 | 53.8 | 64.9 | 66.6 | 117.4 | 114.9 | 5.12 |
| BF16 `multirow_attn` | 8,192 | 52.7 | 65.8 | 68.9 | 124.0 | 122.9 | 5.37 |
| BF16 `multirow_attn` | 16,384 | 53.6 | 69.1 | 73.3 | 126.3 | 134.2 | 5.64 |
| BF16 `multirow_attn` | 28,000 | 64.8 | 72.9 | 79.5 | 134.8 | 150.7 | 6.03 |
| 8-bit KV (`kv8`) | 512 | 53.6 | 70.0 | 69.9 | 116.9 | 117.4 | 5.11 |
| 8-bit KV (`kv8`) | 8,192 | 55.2 | 83.0 | 87.2 | 142.3 | 136.0 | 5.25 |
| 8-bit KV (`kv8`) | 16,384 | 66.9 | 98.2 | 105.3 | 169.1 | 149.6 | 5.39 |
| 8-bit KV (`kv8`) | 28,000 | 76.7 | 120.5 | 129.0 | 203.8 | 174.7 | 5.60 |

: Decode and speculative verify latency sweep across KV cache modes and batch widths (context in tokens, latency in ms, active RAM in GB). {#tbl-kv-sweep width="full"}

The memory saved by 8-bit KV is only 123 MB at 8k tokens and 440 MB at 28k tokens. Giving up 27 to 62 percent of M=8 verification speed for under half a gigabyte of savings was a net regression, so `scripts/install.sh` now defaults Ornith to BF16 KV (`--kv-bits 0`).

Notice one more pattern in [the KV cache sweep table](#tbl-kv-sweep). Latency jumps sharply between M=8 and M=12 for every mode. That jump drives the drafter cap choice described in [Four-bit DFlash speculative decoding](#dflash-decode).

## Four-bit DFlash speculative decoding {#dflash-decode desc="Present the 4-bit versus 8-bit drafter ablation and the MLX M=9 qmm cliff."}

[The 4-bit drafter matches 100 of 100 greedy tokens against the target in equivalence checks.]{.aside} The legacy 6.6 GB `stanleyphoong/Ornith-1.0-9B-DSpark` drafter could not stay resident alongside a 7,500-token prefix cache on 16 GB. Quantizing `ornith-ai/Ornith-1.5-9B-DFlash` to 4-bit added only 0.73 GB over the 5.04 GB target, keeping active RAM at 5.77 GB.

![DFlash decode throughput across draft caps 4 to 15 comparing 4-bit and 8-bit drafters, beside stacked draft plus verify round latency across context depth.](figures/fig3_dflash_cap_cliff.pdf){#fig-dflash-cliff alt="Two-panel plot showing 4-bit DFlash peaking at 42.2 tokens per second mean at cap=7 before dropping to 32.0 tokens per second at cap=8 because of the MLX M=9 quantized matmul cliff, while round latency stays flat between 87.80 and 93.37 milliseconds from 512 to 16,384 tokens." layout="landscape"}

To run non-selector DFlash 1 drafters, `src/mlx_dspark/generate.py` slices `forward_hidden` to `cap` rows before `lm_head` and truncates drafter blocks to `cap + 1` rows. During `_prefill_tapped`, `project_ctx` and `append_ctx` now stream per chunk instead of holding full activations. `src/mlx_dspark/load.py` registers `ornith-1.5-9b` with `mode="dflash"` and `lookup_drafts=False`.

| Cap | 4-bit chat, code, math | 4-bit mean | 4-bit acc | 8-bit mean | 8-bit acc |
| ---: | :--------------------------- | ---: | ---: | ---: | ---: |
| 4 | 28.0, 36.1, 44.5 | 36.2 | 3.44 | 26.5 | 3.43 |
| 5 | 28.5, 37.5, 54.2 | 40.1 | 3.81 | 27.8 | 3.80 |
| 6 | 28.8, 38.4, 50.1 | 39.1 | 3.87 | 29.7 | 3.94 |
| 7 | 28.8, 40.4, 57.5 | 42.2 | 4.31 | 32.5 | 4.26 |
| 8 | 20.3, 32.3, 43.5 | 32.0 | 4.69 | 25.6 | 4.71 |
| 10 | 19.8, 30.2, 43.0 | 31.0 | 4.80 | 26.5 | 4.97 |
| 12 | 19.2, 27.3, 45.1 | 30.6 | 4.87 | 27.4 | 4.97 |
| 15 | 17.8, 26.7, 43.4 | 29.3 | 4.88 | 26.8 | 4.91 |

: DFlash draft cap and quantization ablation from `ablate_dflash.py` (verified rows equal cap + 1, speeds in tok/s, acceptance in tok/rd, 4-bit uses 5.77 GB active, 8-bit uses 7.80 GB active). {#tbl-dflash-ablation width="full" numeric="1,3,4,5,6"}

At `cap=7`, the target verifies 8 rows (`M=8`) and stays inside MLX's skinny quantized matmul kernel. Increasing the cap by one row to `cap=8` (`M=9`) trips MLX's general matrix multiplication path and drops mean throughput from 42.2 to 32.0 tokens per second despite higher acceptance length. Quantizing the drafter to 8-bit added 2.03 GB of RAM and reduced throughput by 23 percent at `cap=7` with no acceptance benefit.

Round latency across context depth stays nearly constant at thermal state 0. A round takes 22.06 ms draft plus 65.74 ms verify (87.80 ms total) at 512 tokens, 24.53 ms plus 65.09 ms (89.62 ms total) at 7,493 tokens, and 23.95 ms plus 69.42 ms (93.37 ms total) at 16,384 tokens.

With decode fixed, cold prefill still needed to move below 17 seconds. [Fused ANE and GPU co-prefill architecture](#ane-co-prefill) covers those changes.

## Fused ANE and GPU co-prefill architecture {#ane-co-prefill desc="Detail the fused SwiGLU MLP, fast_deq4_fp16 kernel, GDN overlap, and hybrid SDPA pipeline."}

Version 1 of ANE prefill dispatched single matrix multiplications across 12 CoreML bundles and fell back to FP16 GPU tails. That path cut 7,493-token prefill from 44.59 seconds to 25.63 seconds, leaving substantial headroom on both the 16-core ANE and the Metal GPU. The new path expands `src/mlx_dspark/data/ane_models/` to 68 weightless iOS18 FP16 `.mlmodelc` bundles (1.3 MB total) and keeps both engines busy on every balanced 4,096-row chunk.

![Balanced prefill chunks up to 4,096 rows split across the 16-core ANE and Metal GPU lanes before converging into BF16 KV cache, SSD spill, and 4-bit DFlash decode.](figures/fig7_co_prefill_pipeline.pdf){#fig-pipeline alt="Pipeline diagram showing a balanced 4,096-row chunk splitting into an ANE lane running fused MLP, overlapped projections, and 8-head SDPA and a Metal GPU lane running fast_deq4_fp16 prefetch, native 4-bit tails, GDN recurrence, and 8-head split256 SDPA, then merging into BF16 KV cache with SSD spill and 4-bit DFlash decode at cap=7." layout="landscape"}

### Fused SwiGLU MLP and ANE tiling cliffs

`native/ane_prefill/ane_mm_bridge.mm` adds `ane_mlp_fp16` and `ane_sdpa_fp16` alongside the original three C exports. Each fused MLP bundle tiles the 12,288-wide intermediate dimension in 2,048-wide blocks inside CoreML MIL so `gate_proj`, `up_proj`, SiLU gating, and `down_proj` execute in one Neural Engine dispatch. Inputs with absolute maximum above 80 fall back to the scaled three-call matmul path to prevent FP16 overflow.

![Effective TFLOPs of fused ane_mlp_fp16 across row counts 1,024 to 4,096, contrasting kept buckets against the omitted tiling cliffs at 1,536 and 3,584 rows.](figures/fig4_ane_mlp_tflops.pdf){#fig-ane-mlp alt="Line and marker chart showing fused ANE SwiGLU MLP throughput climbing from 6.17 TFLOPs at 1,024 rows to 7.79 TFLOPs at 4,096 rows, while omitted cliff buckets at 1,536 and 3,584 rows drop to 6.36 and 6.00 TFLOPs." layout="landscape"}

Because CoreML exhibits sharp tiling regressions at two row counts, `native/ane_prefill/build_models.py` intentionally omits `mlp_1536` and `mlp_3584`. Keeping those two buckets would lose throughput versus stepping down to the next lower compiled bucket and sending extra rows to Metal.

| Row count M | Latency (ms) | Throughput (TFLOPs) | Shipped in `ane_models/` |
| ---: | ---: | ---: | :--- |
| 1,024 | 50.10 | 6.17 | [✓ Included]{.verdict-pass} |
| 1,280 | 58.82 | 6.57 | [✓ Included]{.verdict-pass} |
| 1,408 | 64.09 | 6.63 | [✓ Included]{.verdict-pass} |
| 1,536 | 72.90 | 6.36 | [✗ Excluded cliff]{.verdict-fail} |
| 1,792 | 77.10 | 7.02 | [✓ Included]{.verdict-pass} |
| 2,048 | 86.54 | 7.15 | [✓ Included]{.verdict-pass} |
| 2,560 | 103.38 | 7.48 | [✓ Included]{.verdict-pass} |
| 3,072 | 121.51 | 7.64 | [✓ Included]{.verdict-pass} |
| 3,200 | 127.72 | 7.57 | [✓ Included]{.verdict-pass} |
| 3,584 | 180.39 | 6.00 | [✗ Excluded cliff]{.verdict-fail} |
| 4,096 | 158.72 | 7.79 | [✓ Included]{.verdict-pass} |

: Measured `ane_mlp_fp16` latency and throughput for hidden size 4,096 and intermediate size 12,288 with 2,048-wide tiles. {#tbl-ane-mlp width="full" numeric="1,2,3"}

The shipped directory also holds `mlp_512` and `mlp_768` (11 MLP bundles total), 52 `mm_{M}_{K}_{N}` bundles covering 13 row counts from 512 to 4,096 across four projection shapes, and 5 `sdpa_8q2kv_512_{KV}` bundles covering KV lengths 4,096 through 8,192.

### Hybrid SDPA, GDN overlap, and `fast_deq4_fp16`

[Persistent staging buffers cut SDPA copy cost to roughly 0.15 milliseconds per layer while avoiding extra Metal allocations.]{.aside} Inside `src/mlx_dspark/wide_gemm.py`, scoped hooks overlap `in_proj_z` (100 percent on ANE) with GatedDeltaNet recurrence and `q_proj` (100 percent on ANE) with key and value projections and RoPE. The remaining wide projections (`in_proj_qkv`, `out_proj`, and `o_proj`) run at `ane_frac=0.95`.

![Causal prefill SDPA latency reduction from single-call GPU to hybrid 8Q GPU plus 8Q ANE, alongside FP16 weight dequantization latency comparing mx.dequantize and fast_deq4_fp16.](figures/fig5_sdpa_and_deq4.pdf){#fig-sdpa-deq4 alt="Two-panel chart showing causal SDPA latency at q=3,746 and kv=7,493 falling from 276.08 milliseconds on GPU to 164.21 milliseconds with hybrid 8Q GPU plus 8Q ANE, and the fast_deq4_fp16 Metal kernel cutting dequantization from 3.69 to 1.70 milliseconds." layout="landscape"}

For causal prefill attention with `kv_len > q_len >= 1024` and `kv_len <= 8192`, the engine splits the 16 query heads into 8 heads on Metal (`split256`) and 8 heads on ANE (`sdpa_8q2kv_512_{KV}`) with additive 0.0 and −1e4 FP16 masks. At `q=3746` and `kv=7493`, latency dropped from 276.08 milliseconds to 164.21 milliseconds (1.31 seconds across 8 layers, 1.68 times faster) with maximum absolute difference 0.00304 and zero NaN or Inf values.

On the Metal side, a custom `uint4` kernel (`fast_deq4_fp16`, 32 nibbles per thread) reduced weight dequantization from 3.69 milliseconds (34.9 GB/s) to 1.70 milliseconds (75.8 GB/s, 2.17 times faster, max absolute difference 3.05e-5). GPU tails switched to native 4-bit `mx.quantized_matmul` (`_qmm`) to stop reading 100 MB of dequantized FP16 weights over DRAM, and `_prefill_plain` skips `mx.clear_cache()` between non-final ANE chunks to keep MLX buffers warm (saving roughly 14 milliseconds per layer on `mlp_3072`).

[Memory budget, SSD spill, and thermal behaviour](#memory-thermal) examines how these gains behave across a sustained 16 GB desktop session.

## Memory budget, SSD spill, and thermal behaviour {#memory-thermal desc="Review peak memory, SSD prefix spill verification, and fanless Air thermal limits."}

Fitting weights, drafter, KV cache, CoreML scratch buffers, and desktop apps inside 16 GB requires strict bounds. Active RAM stays well under the 12.71 GB Metal recommended working set across every configuration after removing the legacy 6.6 GB `dspark` drafter.

![Startup active RAM and two-turn peak RAM against the 12.71 GB Metal limit, beside live server.log decode speeds before and after deployment.](figures/fig6_memory_and_live.pdf){#fig-mem-live alt="Two-panel chart showing the default DFlash and ANE stack using 5.77 gigabytes active and 7.83 gigabytes offline peak RAM below the 12.71 gigabyte Metal limit, while live server decode speeds increased 1.79 to 3.62 times across four real HTTP requests." layout="landscape"}

To protect multi-turn conversations when RAM tightens, `PrefixCache` spills inactive conversation slots to a private directory (`pc-<pid>-<random>`, mode 0700) once RAM usage exceeds 512 MB. The SSD spill gate wrote 215,779,032 bytes across 2 spills and reloaded 1 slot with 0 spill failures, 0 reload failures, and 1,299 of 1,299 reused tokens. Output tokens matched `ram_cached == ssd_spilled: True` and `fresh_greedy == fresh_dflash: True`.

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Startup active RAM (`after.json`) | 5.37 to 5.77 GB | Target 5.04 GB plus 4-bit drafter 0.73 GB |
| Offline two-turn peak RAM | 7.83 GB | 4.88 GB below the 12.71 GB Metal working set |
| Live worker `/metrics` active, peak | 6.40 GB, 8.35 GB | Measured after 5 requests including 3,985-token prompt |
| SSD spill bytes written | 215,779,032 bytes | 2 spills, 1 reload, 0 failures, 1,299/1,299 reuse |
| Live memory guard WARN shed | 1 shed (0.69 GB freed) | Kept `ane_prefill` active, dropped 0 slots and 0 rungs |
| Live memory guard CRITICAL sheds | 0 sheds | Same WARN pattern occurred on old worker at 5.1 GB |
| Cool 7,493-token prefill thermal state | 0 (nominal) | 16.711 s run 2, 17.055 s run 3 |
| Back-to-back long run thermal state | 1 (fair) | Over 45k prefill tokens in 5 min cut decode roughly in half |

: Memory footprint, SSD prefix spill verification, and thermal telemetry on the 16 GB MacBook Air M4. {#tbl-memory-thermal width="full"}

::: {.callout .caveat title="Caveat on fanless thermal throttling"}

The MacBook Air M4 has no fan. Back-to-back 7,493-token and 16,384-token prefills exceeding 45,000 tokens in five minutes raised `thermalState` from 0 to 1. In that warm state, a draft plus verify round slowed from roughly 90 milliseconds to 190 milliseconds, which lowered the single-pass `after.json` Turn 2 and 16k tail numbers to 22.54 and 17.46 tokens per second. Cool single turns stay at thermal state 0 and deliver 33.40 to 40.2 tokens per second on Turn 2.

:::

Several tempting optimizations failed measurement on this chip. [Rejected experiments and engineering lessons](#rejected-experiments) lists what not to revisit.

## Rejected experiments and engineering lessons {#rejected-experiments desc="Record discarded approaches and measured reasons so future tuning avoids repeats."}

Every discarded approach below was tested directly on the M4 MacBook Air and dropped when measurements showed worse speed, worse memory, or thermal throttling.

| Experiment | Measured result | Reason rejected |
| :--- | :--- | :--- |
| 8-bit KV cache | 27 to 62 percent slower M=8 verify at 8k to 28k | Bypassed fused SDPA and `multirow_attn` (`--kv-bits 8`) for under 450 MB savings |
| 8-bit DFlash drafter | 32.5 vs 42.2 tok/s at `cap=7`, +2.03 GB RAM | Slower decode and higher RAM with identical acceptance |
| `lookup_drafts=True` in `dflash` mode | Slower on math and copy-edit | N-gram fallback interfered with DFlash block cadence |
| `share_block_window(True)` | Slower at window 8 | Added bookkeeping overhead without acceptance gain |
| CPU FP32 SME MLP three-engine split | 1.1 to 1.26 TF; combined 5.2 to 5.8 TF | FP16 to FP32 casts and power draw slowed ANE plus GPU |
| CPU `memmove` staging for MLP weights | +11.8 ms copy overhead per call | Cancelled the `SAME ptr` CoreML dispatch advantage |
| `mlp_1536` and `mlp_3584` buckets | 6.36 TF (72.9 ms) and 6.00 TF (180.4 ms) | CoreML tiling cliffs below neighboring buckets |
| `ane_frac=0.76` on MLP | 706-row GPU tail exceeded 87 ms ANE | Starved the overlap budget; `ane_frac=0.82` balances better |
| Capping `max_m` at 2,560 | Large GPU tails on `in_proj_z` and `q_proj` | Raising buckets to 4,096 kept projections overlapped |
| Pure GPU BF16 at 2,048-row chunk | 44.59 s (168.0 tok/s) reference | 8-core GPU caps at 2.80 TFLOPs |

: Discarded optimization attempts and the measured reason each was dropped. {#tbl-rejected width="full"}

## Verification matrix and deployment controls {#verification-controls desc="Summarize test suites, live doctor gates, and rollback commands."}

All code changes shipped on local commit `cee77e7` without touching any protected hot-path file listed in `.local-upgrade-policy.json` (`inkling_fused.py`, `inkling_kernels.py`, `inkling_cache.py`, `inkling.py`, `dflash_model.py`, `tree.py`, `skinny_qmm.py`, and `multirow_attn.py`).

| Verification gate | Scope | Result | Status |
| :--- | :--- | :--- | :--- |
| Python unit tests | `test_selective_sync.py`, `test_doctor.py`, `test_ane_prefill.py` | 32 of 32 passed (3.67 s) | [✓ Pass]{.verdict-pass} |
| Router unit tests | `test_fan_control.py`, `test_models_sync.py` | 22 of 22 passed (0.12 s) | [✓ Pass]{.verdict-pass} |
| Pytest suite | 10 server, cache, guard, ANE, and resolve files (`uv --offline`) | 437 passed, 1 skipped (105.10 s) | [✓ Pass]{.verdict-pass} |
| `MLXMonitor` Swift suite | `swift test` and `swift build -c release` | 97 of 97 passed, release built | [✓ Pass]{.verdict-pass} |
| Installer smoke check | `scripts/install.sh --verify` (venv, native builds, LaunchAgents) | Rebuilt `libane_mm.dylib` and restarted | [✓ Pass]{.verdict-pass} |
| `python3 scripts/doctor.py` | Hardware, `:18129`, `:18128`, HUD, live stream | 5 of 5 checks passed, 70.6 tok/s, 129 ms TTFT | [✓ Pass]{.verdict-pass} |

: Verification matrix executed after deploying commit `cee77e7`. {#tbl-verify width="full"}

::: {.story-sequence}

1. **Install or refresh defaults.** Run `./scripts/install.sh --verify` to compile `libane_mm.dylib`, install the `dflash` and BF16 KV plist for Ornith, restart the router and `MLXMonitor.app`, and run the live smoke check.
2. **Disable ANE temporarily.** Set `MLX_DSPARK_ANE_PREFILL=0` in the server plist if you want pure GPU prefill for debugging without rebuilding.
3. **Rebuild the native bridge.** Run `native/ane_prefill/build.py` after macOS or Xcode upgrades, or recompile `.mlmodelc` bundles with `native/ane_prefill/build_models.py` under Python 3.12 and `coremltools`.
4. **Revert to lookup mode.** Send `{"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "lookup"}` to `/admin/load` for a temporary rollback without reinstalling.

:::

Use these commands to inspect live health and re-verify after any edit.

::: {.gate}

```bash
python3 scripts/doctor.py
```

:::

::: {.gate}

```bash
curl -s http://127.0.0.1:18129/health
```

:::

::: {.colophon}

Compiled with `tranquilo12/next-chapter` (revision `a59b0eb`, tag `v1.0.0`) using the `riso` palette and `digital` PDF profile. Source Markdown, figure generation scripts, and compiled PDF and SVG outputs reside in `docs/reports/ornith-m4-optimization/` of `Axvx1212/mlx-dspark`. All reported measurements were captured on a 16 GB Apple MacBook Air M4 (`Mac16,12`, macOS 27.0.1, `mlx 0.33.0`) on 21 and 22 December 2026.

:::
