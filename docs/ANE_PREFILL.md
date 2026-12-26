# ANE+GPU prefill notes for M4 16 GB

This document records the changes, measurements, trade-offs, rejected experiments, and verification runs from optimizing `ornith-ai/Ornith-1.5-9B-MLX-4bit` on an Apple M4 MacBook Air with 16 GB of unified memory.

## Machine and workload

The test machine is a fanless Apple MacBook Air M4, model `Mac16,12`, running macOS 27.0.1 with 16 GB of unified memory. It has a 10-core CPU with 4 performance cores, 6 efficiency cores, and 1 shared SME unit. Its 8-core Metal GPU reaches 2.80 TFLOPs in MLX and 2.67 TFLOPs in Apple MPS FP16. Its 16-core Apple Neural Engine, or ANE, reaches 6.0 to 6.5 TFLOPs on dynamic FP16 matrix multiplication at about 4 W.

The server runs `mlx 0.33.0` and `mlx-dspark` with `local.inkling-mlx` on port 18129, the pool router on port 18128, and `MLXMonitor.app` in the menu bar.

The target model is `ornith-ai/Ornith-1.5-9B-MLX-4bit`, a `qwen3_5_text` model with 32 layers, 24 GatedDeltaNet layers, 8 SDPA layers, hidden size 4096, intermediate size 12288, vocabulary size 248320, and 4-bit affine quantization with group size 64. Its `QuantizedLinear` layers hold 6.919 billion parameters and require 103.68 TFLOPs for a 7,493-token prefill. Those linear projections account for about 92 percent of prefill time. The 24 GatedDeltaNet kernels take 0.72 seconds total, Conv1d plus SiLU takes 0.21 seconds, and the 8 SDPA layers take 2.31 seconds.

The client is the Pi coding agent in T3 Code. Each Turn 1 request sends 7,000 to 7,500 tokens of system prompt and tool definitions, and Turn 2 reuses the cached prefix.

## What improved and what got worse

### Benchmark comparison

| Metric | Old dspark mode | GPU lookup mode | ANE+GPU lookup mode | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| Turn 1 cold TTFT for 7,493 tokens | 46.33 s | 39.35 s | 27.28 s, then 26.97 s on repeat | Faster by 1.70x over dspark mode and 1.44x over GPU lookup mode |
| Turn 1 wall time | 53.90 s | 46.81 s | 39.64 s for 256 tokens, 34.16 s for 160 tokens | Faster |
| Startup peak RAM | 13.48 GB | 5.14 GB | 5.14 GB | Lower by 8.34 GB |
| Steady active RAM for one session | 8.13 GB | 5.55 GB | 5.50 to 5.55 GB | Lower by 2.6 GB |
| Peak RAM across Turn 1 and Turn 2 | 13.48 GB | 8.02 GB | 7.83 GB | Lower by 0.19 GB over GPU lookup mode and 5.65 GB over dspark mode |
| Memory pressure and prefix cache sheds | warn, 2 sheds | normal, 0 sheds | normal, 0 sheds | Prefix cache stays intact between turns |
| Thermal state on fanless MacBook Air | not recorded | not recorded | 0 nominal across all runs | No thermal throttling |
| Turn 2 warm TTFT on prefix hit | 0.99 s | 0.88 s | 1.09 s for 136 new tokens | Same path, since ANE skips inputs under 512 rows |
| Decode speed when not swapping | 28.3 and 44.1 tokens per second | 20.8 and 24.8 tokens per second | 20.6 to 22.1, and 23.6 tokens per second | Slower by 25 to 45 percent versus unswapped dspark mode, equal to GPU lookup mode |
| 48-token greedy smoke decode speed | 46.6 tokens per second | 21 tokens per second | 21.0 tokens per second, 313 ms TTFT | Slower than dspark mode after removing the 6.6 GB drafter |
| Prefill numerical agreement with GPU BF16 | exact reference | exact reference | KL 0.000131, max logit delta 1.70, 0 NaNs | Not bit-identical, same top-1, top-2, and top-5 set |
| Added code and build files | none | none | 51 KB dylib, 204 KB compiled models, fixed shapes | More code and one native build step |

### Trade-offs and limits

1. **Lower single-stream decode speed than unswapped dspark mode.** Removing the 6.6 GB `stanleyphoong/Ornith-1.0-9B-DSpark` drafter stopped the memory guard from evicting the 7,500-token prefix cache and forcing 60-second re-prefills. That change lowered peak decode speed from 28 to 44 tokens per second down to 21 to 24 tokens per second. Lookup n-gram drafting still runs on copied code and averaged 1.26 tokens per round, reaching 9 tokens per round on repeated code blocks.
2. **Prefill is no longer bit-identical to GPU BF16.** The ANE executes dynamic matrix multiplications in FP16, and the engine scales any activation tensor with a maximum absolute value above 32.0 down before casting to FP16. On the full 32-layer 7,493-token prompt, KL divergence from the GPU BF16 reference was 0.000131, NaN count was 0, and the top-1, top-2, and top-5 tokens matched. The library `wide_matmul` function keeps ANE disabled by default so `tests/test_wide_gemm.py` stays bit-identical.
3. **Only four matrix shapes run on ANE.** The 12 compiled `.mlmodelc` bundles cover row counts 1408, 1024, and 512 for `(K, N)` shapes `(4096, 12288)`, `(12288, 4096)`, `(4096, 8192)`, and `(4096, 4096)`. Models with other hidden sizes, such as Inkling-2-Mini at 2048 or Qwen3-14B at 5120, fall back to GPU and CPU prefill until someone compiles matching bundles.
4. **The final partial chunk runs below peak utilization.** A 7,493-token prompt splits into chunks of 2048, 2048, 2048, and 1349 tokens. The 1349-row chunk uses the 1024-row ANE bundle plus 325 GPU rows and takes 5.77 seconds. A closer row bucket or padding to 1408 may save about 1.5 seconds.
5. **Two cached 7,500-token sessions remain tight on 16 GB.** One session holds 5.55 GB active RAM and 7.83 GB peak RAM with 0 sheds. Caching two separate 7,500-token sessions at once raises active RAM to 6.00 GB and peak RAM to 8.34 GB, which may trigger a memory guard warning when heavy desktop apps run alongside the server.
6. **The native bridge requires Apple Silicon and Xcode command line tools.** `native/ane_prefill/build.py` compiles `src/mlx_dspark/libane_mm.dylib` locally with `clang++` against `CoreML.framework`. The `.gitignore` file excludes the compiled binary, matching `_inkling_turbo_moe*.so`. If the binary is absent or the host is not Apple Silicon, `get_ane_prefill()` returns `None` and the server runs normal GPU prefill.
7. **The doctor script averages prefill time into its speed printout.** `scripts/doctor.py` reads cumulative `mean_tokens_per_sec` from `/metrics`, which divides total completion tokens by total wall time including long prefills. After two 7,500-token cold runs, the doctor output prints 8.8 tokens per second even though the live 48-token greedy request ran at 21.0 tokens per second with 313 ms TTFT.

## Changes made

### LaunchAgent settings outside git

We updated `~/Library/LaunchAgents/local.inkling-mlx.plist` to switch from `--mode dspark --drafter stanleyphoong/Ornith-1.0-9B-DSpark` to `--mode lookup`. All other flags stayed the same: `--model ornith-ai/Ornith-1.5-9B-MLX-4bit`, `--context-window 32768`, `--prefix-cache-rungs 2048`, `--max-batch 1`, `--default-temperature 0.6`, `--default-top-p 0.95`, and `--default-top-k 20`.

The previous `dspark` plist is saved as `local.inkling-mlx.plist.dspark.bak` in the conversation scratch directory. The 6.6 GB `stanleyphoong/Ornith-1.0-9B-DSpark` checkpoint remains in the Hugging Face cache.

### Repository changes in commit 7934f29

1. `native/ane_prefill/ane_mm_bridge.mm` implements a zero-copy Objective-C++ CoreML bridge with `ane_load_model`, `ane_free_model`, and `ane_matmul_fp16`. It configures `MLComputeUnitsCPUAndNeuralEngine` and wraps MLX unified-memory pointers in `MLMultiArray` without copying buffers.
2. `native/ane_prefill/build.py` compiles `src/mlx_dspark/libane_mm.dylib`, a 51 KB shared library.
3. `src/mlx_dspark/data/ane_models/*.mlmodelc` stores 12 weightless compiled CoreML MIL bundles totaling 204 KB. The three `12288` by `4096` bundles split `K` into three `4096`-wide matrix multiplications and sum them inside MIL, because CoreML falls back to the CPU whenever a single matrix multiplication has `K` greater than 8192. That split reduced `(1408, 12288, 4096)` latency from 74.5 ms on CPU to 24.17 ms on ANE, a 3.08x speedup.
4. `src/mlx_dspark/ane_prefill.py` defines `ANEPrefillEngine` and `get_ane_prefill()`. It dispatches `m_ane` rows to ANE while launching the remaining `rows - m_ane` rows and the next layer's FP16 weight dequantization on the Metal GPU via `mx.async_eval`. It guards against FP16 overflow by dividing inputs by `max(|x|) / 32.0` whenever `max(|x|)` exceeds 32.0, then multiplying the output back in the model's native dtype. It caches `(x16_a, scale)` across sibling projections that share the same input tensor, such as `gate_proj` with `up_proj` and `in_proj_qkv` with `in_proj_z`. It uses a 2-slot output buffer ring per `(m_ane, out_n)` with a `_pending_out` guard so the engine skips per-layer `mx.eval(y)` flushes and avoids buffer aliasing even for three or more same-shape siblings. `end_chunk()` and `release_scratch()` free all scratch buffers when prefill ends. `benchmark_gain(model)` times a 2048-row forward on the widest supported layer against GPU dequantize plus GEMM and measured 1.89x on this M4.
5. `src/mlx_dspark/wide_gemm.py` moves `w.astype(mx.float32)` inside `with mx.stream(mx.cpu):` in `_split_call` and `measure_cpu_split` so non-ANE CPU splits do not serialize behind the Metal GPU. It also adds an optional `ane=None` parameter to `wide_matmul()`, routes supported wide calls to `_ane.matmul`, skips `_cpu_split` fallthrough on small unsupported layers such as `k_proj`, `v_proj`, and `in_proj_ba` while ANE is active, and calls `_ane.release_scratch()` on exit.
6. `src/mlx_dspark/generate.py` adds the `ANE_PREFILL` module global, includes it in `stock_kernels()`, passes `ane=ANE_PREFILL` to `wide_matmul()` in `_prefill_plain` and `_prefill_tapped`, and calls `ANE_PREFILL.end_chunk()` between prefill chunks.
7. `src/mlx_dspark/calibrate.py` bumps the CPU-split cache key to `cpusplit32v2` and adds `apply_ane_prefill(target, target_repo=...)`. The probe runs once per machine, MLX version, and model, caches its result under `aneprefill`, and enables ANE+GPU prefill only when measured gain is at least 1.15x. Larger-GPU chips such as M4 Max and M4 Ultra therefore stay on GPU prefill.
8. `src/mlx_dspark/server.py` and `src/mlx_dspark/cli.py` call `apply_ane_prefill()` during model load, and `server.py` exposes `"ane_prefill"` in `GET /health`.
9. `scripts/install.sh`, `.gitignore`, and `.local-upgrade-policy.json` compile `libane_mm.dylib` during installation, ignore the compiled dylib in git, and list the new ANE files under `owned_paths` so `mlx-dspark-upgrade` keeps them.
10. `tests/test_ane_prefill.py` adds 7 unit tests for hybrid accuracy, K-split accuracy, overflow scaling, 3D inputs with bias, decode-width and unsupported-shape fallback, scratch cleanup, and three-sibling non-aliasing.

## Rejected experiments

Do not repeat these approaches on a base M4 MacBook Air:

| Experiment | Measured result | Reason rejected |
| :--- | :--- | :--- |
| Pure GPU wide GEMM at chunk 2048 in BF16 | 42.07 s, 178.1 tokens per second | The 8-core M4 GPU caps at 2.80 TFLOPs in MLX, so 103.68 TFLOPs has a 37-second hardware floor. |
| CPU `mx.quantized_matmul` | Over 90 s | The CPU kernel runs a slow scalar loop. |
| Original `wide_gemm` CPU split with `w.astype(f32)` on the GPU stream | 97 ms versus 76 ms GPU only | Casting weights on the GPU stream forced the CPU to wait for the GPU. Moving the cast to the CPU stream fixed this to 1.40x on a single matrix multiplication. |
| `mx.async_eval` across 32 lazy CPU+GPU layers | 0.58x to 0.94x | Queue drift across layers broke CPU and GPU overlap. |
| Two-step FP32 CPU+GPU at chunk 3750 | 44.98 s, 9.72 GB peak, thermal state 1 | Power draw triggered MacBook Air thermal throttling in Chunk 2. |
| Two-step BF16 CPU+GPU at chunks 2048 and 2500 | 34.57 s with chunk times 7.94, 9.12, 10.11, and 7.40 s | Combined CPU SME and GPU draw of 24 to 28 W caused MacBook Air power downclocking after 8 seconds. |
| CoreML ANE without K-split on `(1408, 12288, 4096)` | 74.5 ms, 1.9 TFLOPs | CoreML routed `K > 8192` to the CPU. Splitting into three 4096-wide matrix multiplications brought latency to 24.17 ms at 5.86 TFLOPs. |
| Pure ANE at 2048 rows with idle GPU | 37.41 s, 25.52 s ANE plus 11.71 s prep | Leaving the GPU idle wasted 2.8 TFLOPs. Splitting 1408 rows to ANE and 640 rows to GPU with async weight dequantization cut standalone time to 25.61 s. |
| Live server ANE+GPU with per-layer `mx.eval(y)`, synchronous `xg16`, and `_cpu_split` fallthrough | 30.64 s, then 30.58 s on repeat | The 736 synchronous GPU flushes and CPU fallback on small projections added 3.4 to 5 seconds. Switching to the 2-slot ring, async GPU tail, and GPU-only small layers brought live TTFT to 27.28 s and 26.97 s. |
| `in_proj_qkv` on the GPU while the ANE runs `in_proj_z` (oMLX keeps it off the ANE) | 9 to 12 percent slower prefill, drift from float32 +8 percent (95 percent interval -11 to +32) | The projection was never the problem: scaled right, it is as exact on the ANE as on the GPU. oMLX's finding is for INT8 ANE programs, these run in FP16. |

## Verification runs

### Unit tests

Run the unit suites with:

```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
"$PY" -m unittest tests/test_ane_prefill.py tests/test_selective_sync.py tests/test_doctor.py -v
PYTHONPATH="apps/MLXMonitor/router" "$PY" -m unittest apps/MLXMonitor/router/test_fan_control.py -v
```

Results on commit `7934f29`:

- `tests/test_ane_prefill.py` passed 7 of 7 tests in 1.29 seconds.
- `tests/test_selective_sync.py` passed 9 of 9 tests, including `test_required_invariants_hold_on_repo`.
- `tests/test_doctor.py` passed 6 of 6 tests.
- `apps/MLXMonitor/router/test_fan_control.py` passed 5 of 5 tests.
- `tests/test_wide_gemm.py` passed all core context-manager checks and all 6 bit-identity combinations across 4-bit and 8-bit weights in float32, float16, and bfloat16.

### Standalone full-model prefill check

On `ornith-ai/Ornith-1.5-9B-MLX-4bit` with the 7,493-token prompt, standalone ANE+GPU prefill finished in 25.61 seconds at 292.6 tokens per second, compared with 42.07 seconds for GPU BF16 reference prefill. The four chunk times were 6.13 seconds for 2048 tokens, 6.69 seconds for 2048 tokens, 7.02 seconds for 2048 tokens, and 5.77 seconds for 1349 tokens. KL divergence against the GPU BF16 reference logits was 0.000131, maximum absolute logit difference was 1.703, NaN count was 0, top-1 token 760 and top-2 token 9764 matched, and the top-5 token set matched. Peak memory was 7.70 GB and thermal state stayed at 0.

### Live server benchmark on port 18129

We ran the two-turn coding prompt plus a back-to-back second cold Turn 1 against `http://127.0.0.1:18129/v1/chat/completions` with temperature 0.6, top_p 0.95, and top_k 20:

- Turn 1 cold with 7,493 prompt tokens reached 27.28 seconds TTFT, 39.64 seconds wall time, 256 completion tokens, and 20.6 tokens per second decode. Active RAM was 5.50 GB, peak RAM was 7.83 GB, pressure was normal, sheds were 0, and thermal state was 0. The reply identified the `a - b` bug in `calc.py` and returned `a + b`.
- Turn 2 warm with 7,629 prompt tokens reached 1.09 seconds TTFT, 13.77 seconds wall time, 300 completion tokens, and 23.6 tokens per second decode. Active RAM was 5.55 GB, peak RAM was 7.83 GB, pressure was normal, sheds were 0, and thermal state was 0.
- Turn 1b cold back-to-back with 7,510 prompt tokens reached 26.97 seconds TTFT, 34.16 seconds wall time, 160 completion tokens, and 22.1 tokens per second decode. Active RAM was 6.00 GB, peak RAM was 8.34 GB, pressure was normal, sheds were 0, and thermal state was 0.
- A 48-token greedy smoke request reached 313 ms TTFT, 2.55 seconds wall time, and 21.0 tokens per second decode.
- `python3 scripts/doctor.py` passed 5 of 5 checks across Hardware and Runtime, Primary Worker, Pool Router, MLXMonitor UI, and Live Inference.

## Runtime controls and rollback

- Set `MLX_DSPARK_ANE_PREFILL=0` to disable ANE+GPU prefill without editing code.
- Set `MLX_DSPARK_ANE_PREFILL=force` to enable ANE+GPU prefill without running the startup benchmark.
- Rebuild the native CoreML bridge with:

```bash
"$HOME/.local/share/inkling-mlx/venv/bin/python" native/ane_prefill/build.py
```

- Delete or edit `~/.cache/mlx_dspark/calibration.json` to re-run the cached `aneprefill` and `cpusplit32v2` probes.
- To restore `dspark` mode, copy `local.inkling-mlx.plist.dspark.bak` over `~/Library/LaunchAgents/local.inkling-mlx.plist`, run `launchctl bootout`, wait for the worker to exit, and run `launchctl bootstrap`.

## Possible next steps

1. **Speed up partial tail chunks.** Add an 896-row or 1280-row `.mlmodelc` bundle, or zero-pad row counts within 10 percent of 1408, to cut another 1.0 to 1.5 seconds from the 1349-token final chunk.
2. **Fuse `gate_proj` and `up_proj`.** Running a single `4096` by `24576` ANE call per MLP block removes one dispatch per layer.
3. **Compile bundles for more model sizes.** Use `uv run --no-project --with coremltools` to build `.mlmodelc` bundles for hidden sizes 2048, 3072, and 5120, keeping K-split tiles at or below 4096 whenever `K` exceeds 8192.
4. **Test 8-bit KV cache quantization.** Passing `--kv-bits 8` may reduce RAM pressure when holding multiple 16,000-token to 32,000-token threads cached on 16 GB.
5. **Revisit speculative decoding if a smaller drafter appears.** An Ornith 1.5 drafter under 2 GB may raise decode speed back above 30 tokens per second without pushing 16 GB unified memory into swap while keeping ANE+GPU cold prefill enabled.

## Follow-up optimization pass with 4-bit DFlash, fused ANE MLP, and hybrid SDPA

A follow-up pass on the same 16 GB MacBook Air M4 (`Mac16,12`, `mlx 0.33.0`) replaced the earlier `lookup`, `--kv-bits 8`, and 12-bundle ANE configuration with four changes.

1. **Four-bit `ornith-ai/Ornith-1.5-9B-DFlash` (+0.73 GB over the 5.04 GB target).** Block truncation limits draft verification to `cap + 1` rows (`cap=7`, right before MLX's `M=9` quantized matmul cliff). The engine slices hidden states before `lm_head`, streams `project_ctx` chunk by chunk during `_prefill_tapped`, and leaves `lookup_drafts` off.
2. **BF16 KV cache (`--kv-bits 0`).** Ornith uses only 32 KB per token in BF16 across its 8 full-attention layers. `QuantizedKVCache` bypassed `mx.fast.scaled_dot_product_attention` and `multirow_attn`, which slowed `M=8` verify by 27 percent at 8k, 44 percent at 16k, and 62 percent at 28k context.
3. **Fused tiled SwiGLU MLP on ANE (`ane_mlp_fp16`, 2048-wide tiles).** Peak throughput reaches 7.79 TFLOPs on `mlp_4096_4096_12288`. A fused `uint4` Metal kernel (`fast_deq4_fp16`) runs weight dequantization 2.17 times faster than `mx.dequantize`. Metal keeps native 4-bit `mx.quantized_matmul` GPU tails so it avoids 100 MB FP16 weight reads. Inputs with `max(|x|) > 80` fall back to the scaled three-call matmul path.
4. **Scoped GDN and attention overlap plus hybrid SDPA (`ane_sdpa_fp16`).** Inside `wide_matmul(..., ane=eng)`, the engine overlaps `in_proj_z` with GDN recurrence and `q_proj` with K/V projection (`ane_frac=0.95` on `in_proj_qkv`, `out_proj`, and `o_proj`; `1.0` on `in_proj_z` and `q_proj`). Current 16 GB defaults cap `preferred_chunk` to `2048` and MLX's retained buffer cache to `256 MB` (tunable via `MLX_DSPARK_ANE_PREFILL_CHUNK` and `MLX_DSPARK_CACHE_LIMIT_MB`); historically commit `cee77e7` used `4096` and an unbounded buffer pool. Causal SDPA for `kv_len > q_len >= 1024` and `kv_len <= 8192` splits into 8 query heads on GPU (`split256`) and 8 query heads on ANE (`sdpa_8q2kv_512_{4096..8192}`). `src/mlx_dspark/data/ane_models/` holds 68 `.mlmodelc` bundles (1.3 MB total) and omits cliff buckets `mlp_1536` and `mlp_3584`.

### Measured before and after on M4 MacBook Air 16 GB

| Metric | Previous (`lookup`, `kv8`, 12-bundle ANE) | Default (`dflash` 4-bit, BF16 KV, 68-bundle ANE) | Speedup |
| :--- | :---: | :---: | :---: |
| Short greedy decode mean (chat, code, math) | 20.03 tok/s (18.55, 19.22, 22.31) | 48.98 tok/s (34.69, 44.71, 67.55) | **2.45×** (2.61× at 52.3 tok/s cool) |
| Short sampled decode mean (T 0.6, p 0.95, k 20) | 20.17 tok/s | 45.06 tok/s | **2.23×** |
| Copy-edit greedy and sampled decode | 21.16 and 21.66 tok/s | 33.08 and 38.32 tok/s | **1.56× and 1.77×** |
| Cold prefill, 3,216 tokens | 10.925 s (294.4 tok/s) | 7.127 s (451.3 tok/s) | **1.53×** |
| Cold prefill, 7,493 tokens (cool, thermal 0) | 25.628 s (292.4 tok/s) | 22.995 s (325.9 tok/s, prefix cache off; hist. `cee77e7`: 16.711 s / 448.4 tok/s, run 3 at 17.055 s) | **1.11×** (hist. `cee77e7`: 1.53× / 2.67× vs GPU BF16 44.59 s) |
| Cold prefill, 12,182 tokens (server, nominal) | not measured | 44.68–45.11 s (270.1–272.6 tok/s) | — |
| Turn 2 warm decode (cool, thermal 0, reuse 7,492) | 21.80 tok/s (acc 1.59) | 33.40 tok/s (acc 3.57) | **1.53×** |
| Round latency at 512, 7,493, 16,384 ctx (thermal 0) | not measured | 87.80, 89.62, 93.37 ms/round | flat depth slope |
| Prefill KL vs GPU BF16 (one 7,493-token prompt) | 0.000096 | 0.000143 (0 NaN, top-1, top-2, top-5 match) | quality preserved |
| Active and peak RAM | 4.69 to 5.79 GB, 6.61 GB peak | 5.37 to 6.87 GB, 7.83 GB peak | fits inside 16 GB |
| PrefixCache SSD spill round-trip | not measured | `spills=2`, `reloads=1`, `reuse=1299/1299` | exact match to RAM cache |

`scripts/install.sh` (the `ornith` profile), `src/mlx_dspark/load.py` (the `ornith-1.5-9b` entry), and `MLXMonitor`'s `DefaultModel.mode` all default to `dflash` with BF16 KV (`--kv-bits 0`).

### 2×2 chunk and cache-limit A/B at 7,493 tokens (16 GB, prefix cache off, nominal)

| Config | Mean tok/s | Mean prefill | Peak MLX | Max swap delta |
| :--- | :---: | :---: | :---: | :---: |
| `chunk=2048`, `cache_limit=256 MB` (defaults) | 325.86 | 22.995 s | 6.591 GB | +0.000 GB |
| `chunk=4096`, `cache_limit=256 MB` | 367.01 | 20.416 s | 7.187 GB | +0.000 GB |
| `chunk=2048`, `cache_limit=0` | 358.41 | 20.910 s | 6.591 GB | +0.000 GB |
| `chunk=4096`, `cache_limit=0` | 381.41 | 19.646 s | 7.187 GB | +0.263 GB |

The `~55 tok/s` difference between `7,493` tokens (`325.9 tok/s`, prefix cache off) and `8,397`/`12,182` tokens (`~270–273 tok/s`, server with prefix cache on) is currently a hypothesis only — prompts and cache settings differed.

### Post-reboot 12k–25k KL checks and 3-prompt × 5-arm decomposition (`8fbff40`)

- `ane_vs_gpu_12000` **failed** the `KL <= 0.01` rule at `KL = 0.0281` (`max |Δlogit| = 1.125`, `top-1` agreed, `top-5 = 5/5`, `24/24` matching greedy tokens). `ane_vs_gpu_25000` passed at `KL = 0.00237` (`max |Δlogit| = 0.5625`, `24/24`).
- `fused_vs_stock_sdpa_10k` is **invalid**: `_make_prefill_patched` only enables flash when `prev is _ORIG_SDPA`, so with `sdpa_split`/`multirow` patches active both GPU-only arms ran stock SDPA.
- With `SDPA_SPLIT_CFG=None`, `MULTIROW_CFG=None`, prefix cache off, rotated order, and `nominal` start across 3 distinct 12,000-token prompts:

| Arm | `flash_prefill_sdpa` calls | Mean tok/s | Peak | Mean KL vs `R` | Worst KL vs `R` | Max \|Δlogit\| | Top-1 / Exact 24 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R` (GPU, flash off, 2048) | 0, 0, 0 | 153.8 | 8.42 GB | — | — | — | ref |
| `R2` (GPU, flash off, 1024) | 0, 0, 0 | 136.4 | 7.86 GB | 0.00205 | 0.00452 | 0.531 | 3/3 / 3/3 |
| `F` (GPU, flash on, 2048) | 40, 40, 40 | 147.1 | 8.76 GB | 0.00320 | 0.00604 | 0.688 | 3/3 / 2/3 |
| `N` (ANE, flash on, 2048) | 16, 16, 16 | 296.9 | 6.67 GB | 0.00540 | 0.01128 | 1.297 | 3/3 / 2/3 |
| `N2` (ANE, flash off, 2048) | 0, 0, 0 | 291.6 | 6.67 GB | 0.00671 | 0.01589 | 1.172 | 3/3 / 1/3 |

Reading fixed in advance (`N` worst KL `<= 3 × R2` worst KL): `0.01128 <= 0.01355` (`2.50×`) → normal rounding (`top-1` agreed 3/3 across all arms, `0` near-tie flips). **That reading was wrong; see the next section.** It compared one final token per prompt, which is too few to tell the arms apart.

### Where the ANE drift came from: the built-in SiLU

The same three-arm question, asked with a float32 run as the reference and scored at 264 positions in the last 2,000 tokens of each of 3 new 12,000-token prompts (code, docs, tests; 792 positions). The prompt behind the `0.0281` above was not kept, so this does not replay it.

| Prefill | Mean KL vs float32 | Median | p95 | Positions over 0.01 | Top-1 agrees | Layer 19 output error, prompt 1 | Mean tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPU BF16, chunk 2048 | 0.0013 | 0.0001 | 0.0038 | 1.6% | 98.7% | 2.0% | 148 |
| GPU BF16, chunk 1024 | 0.0012 | 0.0001 | 0.0032 | 1.4% | 99.2% | 2.0% | 145 |
| ANE, `mb.silu` (before) | 0.0074 | 0.0010 | 0.0263 | 13.9% | 97.5% | 5.8% | 342 |
| **ANE, `tanh` SiLU (now)** | **0.0032** | **0.0004** | **0.0111** | **5.6%** | **99.2%** | **3.6%** | **340** |

- **Cause.** The M4 ANE evaluates CoreML's `silu` from a coarse table: up to `0.015` off near `x = ±0.5` (`silu(0.5)` reads `0.296`, not `0.311`). `x * sigmoid(x)` gives the same bits. The ANE's 4,096-long dot products are fine on well-scaled inputs, `0.03%` rms, ordinary FP16 rounding; on small ones they were not, see "FP16's range" below.
- **Check that it is the cause.** At 3,000 tokens, a GPU prefill with only that SiLU error added to its MLPs drifted as far as the real ANE MLP did (mean KL `0.0029` against `0.0027`; plain GPU `0.0004`). Moving only attention to the ANE changed nothing measurable (`0.0005`).
- **Fix.** The `mlp_*` bundles compute SiLU as `x * (0.5 * tanh(0.5 * x) + 0.5)`, the same function. Its table is about 8 times closer (rms `0.0005` against `0.0041` for `|x| < 2`, max `0.0036`), and it is exact in both tails. One MLP call costs about 6% more; at 12,000 tokens the whole prefill's speed did not measurably change.
- **What was left.** After this the ANE path was still about twice as far from float32 as the GPU. That was FP16 underflow, fixed since: see "FP16's range" below. Roughly 5% of positions passed `0.0281` with `mb.silu`, so a one-position check failed on it by chance about 1 time in 20. Judge changes here over many positions against float32.

`tests/test_ane_prefill.py` reads the SiLU curve back out of every `mlp_*` bundle, so a stale bundle or a CoreML update that folds `tanh` back into the table fails there. Rebuild the bundles with `native/ane_prefill/build_models.py --only mlp`.

### Known limits on 16 GB

- **Growing a reopened ~46k-token chat past ~54k:** Reloading the spilled `46,337`-token `C3` slot and prefilling to `55,840` tokens reached `11.24 GB` active+cache (`11.04 + 0.21 GB`, `5.70 GB` swap) at `54,166` tokens. Active memory was `~510 MB` higher than the earlier `f4d382e` `C4` run; three extra preserved rungs are only `~150 MB`, so rungs do not explain most of it. Post-46k compaction resume (`D1`) and Pi's ~49k compaction boundary stay within budget (`<= 3.95 GB` swap).
- **GPU-only prefill at 56k tokens:** The GPU-only arm of `ane_vs_gpu_56000` reached `11.21 GB` active+cache (`11.13 + 0.08 GB`, `3.94 GB` swap) at `53,248 / 56,000` tokens.
- **Flash prefill skipped in GPU-only mode while `sdpa_split` is on:** `_make_prefill_patched` in `src/mlx_dspark/sdpa_split.py` checks `prev is _ORIG_SDPA`, so GPU-only mode falls back to stock chunked SDPA when `sdpa_split` / `multirow` patches are installed.

### FP16's range: scaling the ANE's inputs

FP16 holds nothing above 65,504 and loses precision below 0.00006, and the ANE multiplies and adds in it. Two things went wrong, both measured on real activations as the median error of a projection's output rows against float32:

| Where | GPU BF16 | ANE before | ANE now |
| :--- | :---: | :---: | :---: |
| MLP, layer 0 (values around 0.01) | 0.42% | 5.26% | 0.31% |
| MLP, layer 5 | 0.47% | 1.13% | 0.18% |
| `out_proj`, layer 1 (input peak 1.9) | 0.17% | 1.71% | 0.15% |
| `in_proj_qkv`, layer 5 (input peak 48) | 0.20% | 0.28% | 0.17% |

- **Small values underflowed.** The products of small activations and small weights fell under FP16's normal range. Linear projections now scale their input so that its peak lands in [64, 128). The fused MLP can't, since SiLU is not linear, so it scales `down_proj` by 16 and divides the output.
- **Large inputs were rounded twice more.** Inputs peaking above 32 were divided by `peak / 32` in BF16. Every scale is now a power of two, which is exact.

Prefill of the same three kinds of 12,000-token prompt, scored against a float32 run at 792 positions, with the `tanh` SiLU bundles:

| Prefill | Mean KL vs float32 | p95 | Positions over 0.01 | Top-1 agrees |
| :--- | :---: | :---: | :---: | :---: |
| GPU BF16, chunk 2048 | 0.0013 | 0.0038 | 1.6% | 98.7% |
| ANE before | 0.0032 | 0.0111 | 5.6% | 99.2% |
| **ANE now** | **0.0010** | **0.0030** | **1.4%** | **99.0%** |

That is 67% less drift (95% interval 57% to 75%), lower on each prompt, and level with the GPU. Prefill is 1.0% slower (old and new alternated, 3 runs each at 4,096 tokens), which is the overflow check below. With the older `silu` bundles the gain is smaller, since their SiLU error then dominates: 0.0039 to 0.0024 on one 3,000-token prompt.

- **Overflow is caught.** Scaling up brings the upper limit closer, and nothing checked for it before. A matrix product that overflows on the ANE shows as inf, or far past the limit as rows of zeros; either now sends that product to the GPU. 82 of the 88 linear projections can't overflow whatever their input (row norm of the input times row norm of the weights stays below the limit), so only the other 6 and the MLPs are checked. No product overflowed in 12,000 tokens.
- **An elementwise product is different:** the ANE clips it at 65,504 without a trace. That is why the MLP's gain is on `down_proj` and not on `up_proj`, which would be as exact.
- Saved system prompts carry the prefill's version (`NUMERICS` in `ane_prefill.py`), so those computed before this are computed once more.
