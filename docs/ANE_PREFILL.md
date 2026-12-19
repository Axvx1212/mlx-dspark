# ANE + GPU Hybrid Co-Prefill & M4 16 GB Optimization Notes

This document records the changes, measurements, trade-offs, abandoned experiments, and verification runs performed on this machine so the work can be resumed, audited, or rolled back cleanly later.

---

## 1. Machine & Target Workload

- **Hardware:** Apple MacBook Air M4 (`Mac16,12`, fanless), 10-core CPU (4P+6E, 1 shared SME unit), **8-core GPU** (`2.80 TFLOPs` MLX / `2.67 TFLOPs` MPS FP16 ceiling), **16-core ANE** (`~6.0–6.5 TFLOPs` dynamic FP16 at ~4 W), 16 GB unified memory, macOS 27.0.1.
- **Runtime:** `mlx 0.33.0`, `mlx-dspark` (`local.inkling-mlx` on `:18129`, pool router on `:18128`, `MLXMonitor.app`).
- **Model:** `ornith-ai/Ornith-1.5-9B-MLX-4bit` (`qwen3_5_text`, 32 layers: 24 GatedDeltaNet + 8 SDPA, `hidden=4096`, `intermediate=12288`, `vocab=248320`, 4-bit affine `group_size=64`).
  - Dense `QuantizedLinear` body = `6.919B` params = **`103.68 TFLOPs`** for a 7,493-token prefill (~92% of prefill wall time; 24 GatedDeltaNet kernels = `0.72 s`, Conv1d+SiLU = `0.21 s`, 8 SDPA layers = `~2.31 s`).
- **Client workload:** Pi coding agent inside T3 Code (~7,000–7,500-token system prompt + tool schema on Turn 1, multi-turn prefix-cache reuse on Turn 2+).

---

## 2. What Got Better vs. What Got Worse

### A. Overall Before (`dspark` drafter) → After (`lookup` + ANE+GPU Co-Prefill)

| Dimension | Before (`dspark` + 1.0 drafter) | Intermediate (`lookup` GPU-only) | Now (`lookup` + ANE+GPU) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Turn 1 cold TTFT (7,493 tok)** | 46.33 s | 39.35 s | **27.28 s** (repeat: **26.97 s**) | **Much better** (`1.70×` vs `dspark`, `1.44×` vs `lookup`) |
| **Turn 1 total wall time** | 53.90 s | 46.81 s | **39.64 s** (256 tok) / **34.16 s** (160 tok) | **Better** |
| **Startup peak RAM** | 13.48 GB | 5.14 GB | **5.14 GB** | **Much better** (`-8.34 GB`, eliminates startup swap/GPU timeout) |
| **Steady active RAM (1 session)** | 8.13 GB | 5.55 GB | **5.50–5.55 GB** | **Much better** (`-2.6 GB`) |
| **Peak RAM during 7.5k T1+T2** | 13.48 GB | 8.02 GB | **7.83 GB** | **Better** (`-0.19 GB` vs `lookup`, `-5.65 GB` vs `dspark`) |
| **Memory pressure & cache sheds** | `warn` · 2 sheds | `normal` · 0 sheds | **`normal` · 0 sheds** | **Much better** (prefix cache survives between turns) |
| **Thermal throttling (fanless Air)** | not logged | not logged | **`thermalState = 0`** across back-to-back runs | **No throttling** |
| **Turn 2 warm TTFT (prefix hit)** | 0.99 s | 0.88 s | **1.09 s** (136 new tok vs ~115 tok) | **Parity** (ANE is bypassed `<512` rows) |
| **Peak decode speed (when not swapping)** | **28.3 tok/s** (T1) / **44.1 tok/s** (T2) | 20.8 / 24.8 tok/s | 20.6–22.1 / 23.6 tok/s (21.0 greedy) | **Worse vs. unswapped `dspark`** (`-25%` to `-45%`); **parity vs. `lookup`** |
| **Doctor 48-tok greedy headline** | ~46.6 tok/s | ~21 tok/s | **21.0 tok/s** (TTFT 313 ms) | **Worse vs. `dspark`** (removed 6.6 GB drafter) |
| **Numerical exactness (prefill)** | GPU BF16 reference | GPU BF16 reference | FP16 ANE+GPU (**KL = `0.000131`**, `max|Δlogit| = 1.70`, `0` NaNs) | **Slightly worse** (non-bit-identical fp-tie class; same top-1/top-2/top-5 set) |
| **Code & build footprint** | upstream only | upstream only | +1 ObjC++ dylib (`51 KB`), +12 `.mlmodelc` bundles (`204 KB`), fixed shape list | **Added maintenance surface** (gated & cleanly isolated) |

### Summary of What Got Worse / Limitations to Know
1. **Decode tok/s dropped compared to `dspark` (when `dspark` wasn't thrashing):** Removing `stanleyphoong/Ornith-1.0-9B-DSpark` (6.6 GB) was necessary to stop macOS `memory_guard` from repeatedly shedding the 7k prefix cache and causing 60s re-prefills. The trade-off is losing speculative drafting (~28–44 tok/s → ~21–24 tok/s). Lookup n-gram drafting still kicks in on code/copy runs (`~1.26 tok/rd` average, up to `9 tok/rd` on repeated code).
2. **Prefill is no longer bit-identical to pure GPU BF16:** ANE computes dynamic matmuls in FP16 (with dynamic `max|x| > 32` downscaling to prevent FP16 overflow). On the full 32-layer 7,493-token forward, KL divergence vs. GPU BF16 is `0.000131` with identical top-1/top-2 tokens and identical top-5 set. The library `wide_matmul()` default leaves ANE off (`ane=None`) so `test_wide_gemm.py` bit-identity tests remain untouched.
3. **Fixed compiled MIL shapes:** The 12 bundled `.mlmodelc` graphs cover `M ∈ {1408, 1024, 512}` × `(K, N) ∈ {(4096, 12288), (12288, 4096), (4096, 8192), (4096, 4096)}`. Models with different hidden/FFN sizes (e.g. `hidden=2048` like Inkling-2-Mini or `hidden=5120` like Qwen3-14B) automatically fall back to stock GPU/CPU prefill until matching `.mlmodelc` bundles are generated.
4. **Tail chunk underutilization:** A 7,493-token prompt chunks into `2048, 2048, 2048, 1349`. The 4th chunk (`1349` rows) uses `m_ane=1024` + `325` GPU rows (`~5.8 s`), leaving ~1.5 s on the table compared to a closer `M` bucket (e.g., `m_ane=960` or padding to `1408`).
5. **Two concurrent 7.5k sessions still get tight on 16 GB:** A single 7.5k session sits comfortably at `5.55 GB` active / `7.83 GB` peak (`0` sheds). Caching two distinct 7.5k sessions simultaneously reaches `6.0 GB` active / `8.34 GB` peak and can trigger a `warn` shed if other apps (Chrome, etc.) use heavy RAM.
6. **macOS / Apple Silicon + Xcode CLT dependency:** `libane_mm.dylib` is compiled locally with `clang++` against `CoreML.framework` (gitignored like `_inkling_turbo_moe*.so`). If missing or on non-Apple-Silicon, `get_ane_prefill()` silently returns `None`.
7. **Notice on `doctor.py` reported tok/s:** `scripts/doctor.py` reads cumulative `mean_tokens_per_sec` from `/metrics` (`completion_tokens / total_wall_including_prefills`), so after running long 7.5k cold prefills it prints `~8.8 tok/s` even though actual live 48-token decode is `21.0 tok/s` (TTFT `313 ms`).

---

## 3. Changes Made

### A. LaunchAgent Configuration (Outside Git)
- **Active plist:** `~/Library/LaunchAgents/local.inkling-mlx.plist`
  - Changed `--mode dspark --drafter stanleyphoong/Ornith-1.0-9B-DSpark` → `--mode lookup` (no drafter).
  - Kept `--model ornith-ai/Ornith-1.5-9B-MLX-4bit --context-window 32768 --prefix-cache-rungs 2048 --max-batch 1 --default-temperature 0.6 --default-top-p 0.95 --default-top-k 20`.
- **Backup of previous `dspark` plist:** saved in conversation scratch (`local.inkling-mlx.plist.dspark.bak`).
- **Cached drafter weights:** `stanleyphoong/Ornith-1.0-9B-DSpark` (`6.6 GB`) was **left untouched** in the HF cache in case you want to switch back.

### B. Repository Commits (`main`, commit `7934f29`)
1. **`native/ane_prefill/ane_mm_bridge.mm`** — ObjC++ zero-copy CoreML bridge exporting `ane_load_model`, `ane_free_model`, and `ane_matmul_fp16` (`MLComputeUnitsCPUAndNeuralEngine`, `MLMultiArray` wrapping raw MLX unified-memory pointers with no copy).
2. **`native/ane_prefill/build.py`** — Compiles `src/mlx_dspark/libane_mm.dylib` (`51 KB`, gitignored).
3. **`src/mlx_dspark/data/ane_models/*.mlmodelc`** (12 bundles, `204 KB` total) — Weightless compiled MIL graphs for `M ∈ {1408, 1024, 512}` and `(K, N) ∈ {(4096, 12288), (12288, 4096), (4096, 8192), (4096, 4096)}`. The `12288 → 4096` graphs use a **3-way K-split (`3 × 4096`)** summed inside MIL because CoreML falls back to CPU for single matmuls with `K > 8192` (`74.5 ms` → `24.17 ms` = `3.08×`).
4. **`src/mlx_dspark/ane_prefill.py`** — `ANEPrefillEngine` + `get_ane_prefill()`:
   - Runs `m_ane` rows on ANE while concurrently running the remaining `rows - m_ane` tail rows AND next-layer weight FP16 dequantization on Metal GPU via `mx.async_eval`.
   - Dynamic FP16 overflow guard: computes `scale = max(|x|) / 32.0` whenever `max(|x|) > 32.0`, scaling both ANE and GPU FP16 inputs and unscaling back to the model's native dtype (BF16).
   - Sibling input caching: reuses `(x16_a, scale)` across sibling projections sharing the same `x` (`gate_proj`/`up_proj`, `in_proj_qkv`/`in_proj_z`).
   - Pending-safe 2-slot output buffer ring (`(b0, b1)` per `(m_ane, out_n)` with `_pending_out` guard): eliminates per-layer `mx.eval(y)` sync flushes (~3.4 s saved) while preventing buffer aliasing even for 3+ same-shape siblings.
   - `end_chunk()` and `release_scratch()` free all scratch buffers when prefill finishes (0 steady RAM retained).
   - `benchmark_gain(model)` measures 2048-row speedup vs. GPU dequant+GEMM on the widest supported layer (`1.89×` on M4 base).
5. **`src/mlx_dspark/wide_gemm.py`**:
   - Fixed `_split_call` and `measure_cpu_split` so `w.astype(mx.float32)` runs inside `with mx.stream(mx.cpu):` (avoiding GPU↔CPU stream serialization on non-ANE fallback).
   - Added optional `ane=None` parameter to `wide_matmul(...)`; routes eligible wide ops to `_ane.matmul` first, suppresses `_cpu_split` fallthrough for tiny unsupported layers (`k_proj`, `v_proj`, `in_proj_ba`) while ANE is active, and calls `_ane.release_scratch()` on exit.
6. **`src/mlx_dspark/generate.py`** — Added `ANE_PREFILL` module global, included it in `stock_kernels()`, wired `ane=ANE_PREFILL` and `ANE_PREFILL.end_chunk()` into `_prefill_plain` and `_prefill_tapped`.
7. **`src/mlx_dspark/calibrate.py`** — Bumped CPU-split cache key to `cpusplit32v2` and added `apply_ane_prefill(target, target_repo=...)` (cached under `aneprefill`, enables only when measured gain `≥ 1.15×` so large-GPU chips like M4 Max/Ultra are never slowed down).
8. **`src/mlx_dspark/server.py` & `src/mlx_dspark/cli.py`** — Call `apply_ane_prefill()` at load time and expose `"ane_prefill": true|false` in `GET /health`.
9. **`scripts/install.sh`, `.gitignore`, `.local-upgrade-policy.json`** — Auto-build `libane_mm.dylib` during install, gitignore the binary, and register all new ANE files under `owned_paths` so `mlx-dspark-upgrade` preserves them.
10. **`tests/test_ane_prefill.py`** — 7 unit tests covering accuracy, K-split, overflow guard, 3D+bias, decode/unsupported fallback, scratch cleanup, and 3-sibling non-aliasing.

---

## 4. Experiment Log (What Was Tried & Rejected)

Do not repeat these dead ends on base M4 MacBook Air:

| Experiment | Measured Result | Why Rejected / Lesson Learned |
| :--- | :--- | :--- |
| Pure GPU wide GEMM (`chunk=2048`, MLX BF16) | `42.07 s` (`178.1 tok/s`) | 8-core M4 GPU ceiling is `2.80 TF` MLX (`2.67 TF` MPS); `103.68 TF / 2.80 TF = 37 s` hard silicon floor. |
| CPU `mx.quantized_matmul` | `>90 s` | Naive CPU C++ loop, unusable. |
| Original `wide_gemm` CPU split (`w.astype(f32)` on GPU stream) | `97 ms` vs `76 ms` GPU-only | Widening on GPU stream serialized CPU behind GPU. Fixed by moving cast into `mx.stream(mx.cpu)` (`1.40×` single-op). |
| `mx.async_eval` across 32 lazy CPU+GPU layers | `0.58–0.94×` | Multi-layer GPU/CPU queue drift lost overlap. |
| 2-step FP32 CPU+GPU at `chunk=3750` | `44.98 s`, `peak=9.72 GB`, `thermal=1` | Hit MacBook Air PID thermal/power limit in Chunk 2. |
| 2-step BF16 CPU+GPU at `chunk=2048`/`2500` | `34.57 s` (`7.94 / 9.12 / 10.11 / 7.40 s`) | Best CPU+GPU-only result; ~24–28 W combined draw still triggers Air thermal/power downclocking after ~8 s. |
| CoreML ANE un-split `(1408, 12288, 4096)` | `74.5 ms` (`1.9 TF`) | CoreML rejects `K > 8192` on ANE and silently falls back to CPU. Fixed by 3-way `3 × 4096` K-split MIL graph (`24.17 ms`, `5.86 TF`). |
| Pure ANE `M=2048` (GPU idle) | `37.41 s` (`25.52 s` ANE + `11.71 s` prep) | Left 8-core GPU idle during ANE execution. Fixed by `1408` ANE + `640` GPU split + async next-weight dequant (`25.61 s` standalone). |
| Live server ANE+GPU with per-layer `mx.eval(y)` + sync `xg16` + `_cpu_split` fallthrough | `30.64 s` (`30.58 s` repeat) | 736 synchronous GPU flushes + CPU rail wakeup on tiny projections cost ~3.4–5 s. Fixed by 2-slot output ring + async GPU tail + skipping `_cpu_split` when ANE active → **`27.28 s` / `26.97 s`**. |

---

## 5. Verification & Test Commands

### A. Unit Test Suites (All Passed)
```bash
PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
"$PY" -m unittest tests/test_ane_prefill.py tests/test_selective_sync.py tests/test_doctor.py -v
PYTHONPATH="apps/MLXMonitor/router" "$PY" -m unittest apps/MLXMonitor/router/test_fan_control.py -v
```
- `tests/test_ane_prefill.py`: **7/7 PASS** (`1.29 s`) — `(4096, 12288)` hybrid, `(12288, 4096)` K-split hybrid, overflow scale guard (`max|x| ~ 5000`), 3D+bias, decode/unsupported fallback, `wide_matmul` scratch cleanup, 3-sibling non-aliasing.
- `tests/test_selective_sync.py`: **9/9 PASS** (including `test_required_invariants_hold_on_repo`).
- `tests/test_doctor.py`: **6/6 PASS**.
- `apps/MLXMonitor/router/test_fan_control.py`: **5/5 PASS**.
- `tests/test_wide_gemm.py`: core + all 6 `(bits ∈ {4,8} × dtype ∈ {f32,f16,bf16})` bit-identity checks **PASS**.

### B. Standalone Quality & Full-Model Prefill Gate
- Full 32-layer 7,493-token prefill (`ornith-ai/Ornith-1.5-9B-MLX-4bit`):
  - **Time:** `25.61 s` (`292.6 tok/s`) vs. `42.07 s` GPU BF16 reference (`1.64×`).
  - **Chunks:** `(2048, 6.13 s), (2048, 6.69 s), (2048, 7.02 s), (1349, 5.77 s)`.
  - **Quality:** `KL = 0.000131`, `max|Δlogit| = 1.703`, `0` NaNs, identical top-1 (`760`), top-2 (`9764`), and top-5 set.
  - **Peak RAM & Thermals:** `7.70 GB`, `thermalState = 0`.

### C. Live End-to-End Server Benchmark (`http://127.0.0.1:18129`)
- **Turn 1 (cold, 7,493 tok, `T=0.6`, `top_p=0.95`, `top_k=20`):** `TTFT = 27.28 s`, `wall = 39.64 s`, `256 tok`, `decode = 20.6 tok/s`, `active = 5.50 GB`, `peak = 7.83 GB`, `pressure = normal`, `sheds = 0`, `thermal = 0`. Correctly diagnosed `a - b` → `a + b` in `calc.py`.
- **Turn 2 (warm, 7,629 tok, prefix-cache hit):** `TTFT = 1.09 s`, `wall = 13.77 s`, `300 tok`, `decode = 23.6 tok/s`, `active = 5.55 GB`, `peak = 7.83 GB`, `pressure = normal`, `sheds = 0`, `thermal = 0`.
- **Turn 1b (2nd cold back-to-back, 7,510 tok):** `TTFT = 26.97 s`, `wall = 34.16 s`, `160 tok`, `decode = 22.1 tok/s`, `active = 6.00 GB`, `peak = 8.34 GB`, `pressure = normal`, `sheds = 0`, `thermal = 0`.
- **48-token greedy smoke:** `TTFT = 313 ms`, `wall = 2.55 s`, `48 tok`, `decode = 21.0 tok/s`.
- **Doctor gate (`python3 scripts/doctor.py`):** **5/5 PASS** (`Hardware & Runtime`, `Primary Worker`, `Pool Router`, `MLXMonitor UI`, `Live Inference`).

---

## 6. Controls, Rollback & Ideas If You Pick This Up Later

### Runtime Controls
- **Disable ANE prefill without touching code:** set `MLX_DSPARK_ANE_PREFILL=0` in the environment / LaunchAgent plist.
- **Force ANE prefill (skip cached probe):** set `MLX_DSPARK_ANE_PREFILL=force`.
- **Rebuild the native CoreML bridge:**
  ```bash
  "$HOME/.local/share/inkling-mlx/venv/bin/python" native/ane_prefill/build.py
  ```
- **Clear cached calibration** (forces re-probe of `aneprefill` / `cpusplit32v2`): delete or edit `~/.cache/mlx_dspark/calibration.json`.
- **Switch back to `dspark` mode (if you have extra free RAM or a 24+ GB Mac):** restore `local.inkling-mlx.plist.dspark.bak` to `~/Library/LaunchAgents/local.inkling-mlx.plist` and `launchctl bootout` → `launchctl bootstrap`.

### Next Optimizations If You Resume Later
1. **Dynamic/padded `M` for remainder chunks (~1–1.5 s further TTFT gain):** Add an `M=896` or `M=1280` bundle (or zero-pad `1349 → 1408` when within ~10%) so Chunk 4 runs at the same `~8 TF` utilization as Chunks 1–3.
2. **Fused `gate_proj + up_proj` (`4096 → 24576`):** Single ANE call per MLP input cuts dispatch + weight-load overhead by ~1 ms/layer (~0.13 s total across 4 chunks).
3. **Support additional model families:** Generate `.mlmodelc` bundles for `hidden ∈ {2048, 3072, 5120}` using `coremltools` MIL (`uv run --no-project --with coremltools ...`, keeping K-split chunks `≤ 4096` whenever `K > 8192`).
4. **Longer-session RAM headroom:** Test `--kv-bits 8` if you routinely keep multiple 16k–32k threads cached simultaneously on 16 GB.
5. **Re-testing `dspark` with a smaller drafter or `--prefix-cache-slots 1`:** If a smaller (`<2 GB`) Ornith 1.5 drafter is released later, it could recover speculative decode speed (`~35+ tok/s`) without triggering 16 GB swap thrashing while keeping ANE+GPU cold prefill intact.
