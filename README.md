<div align="center">

# mlx-dspark, Ornith on a 16 GB Mac

**A local OpenAI- and Anthropic-compatible coding agent server for Apple Silicon, tuned for Ornith-1.5-9B on a 16 GB MacBook Air with 4-bit DFlash decoding, BF16 KV cache, fused ANE+GPU co-prefill, an SSD-backed prefix cache, a memory guard, and a menu bar monitor.**

<p>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Cold_7.5k_prefill-16.7_s_on_16_GB_M4_Air-0969da?style=flat-square&labelColor=1f2328" alt="16.7 s cold prefill for a 7,493-token prompt on a 16 GB M4 MacBook Air"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Decode_mean-49.0_tok%2Fs_(2.45%C3%97)-0969da?style=flat-square&labelColor=1f2328" alt="49.0 tokens per second mean greedy decode, 2.45 times faster than lookup"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Apple_Silicon-16_GB+-3d444d?style=flat-square&labelColor=1f2328" alt="Apple Silicon, 16 GB or more"></a>
  <a href="#mlxmonitor-ui"><img src="https://img.shields.io/badge/MLXMonitor-macOS_26%2B_SwiftUI-3d444d?style=flat-square&labelColor=1f2328" alt="MLXMonitor macOS 26+ SwiftUI"></a>
  <a href="#connect-a-client"><img src="https://img.shields.io/badge/APIs-OpenAI_%2B_Anthropic-3d444d?style=flat-square&labelColor=1f2328" alt="OpenAI and Anthropic APIs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3d444d?style=flat-square&labelColor=1f2328" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start">Quick start</a> &nbsp;&middot;&nbsp;
  <a href="#how-it-fits-on-16-gb">How it fits</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#connect-a-client">Clients</a> &nbsp;&middot;&nbsp;
  <a href="#mlxmonitor-ui">MLXMonitor</a> &nbsp;&middot;&nbsp;
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ornith-prefill-ladder-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ornith-prefill-ladder-light.png">
  <img alt="Ornith-1.5-9B cold prefill on a 16 GB MacBook Air M4 for a 7,493-token prompt. Legacy dspark mode takes 46.33 seconds at 13.48 GB peak RAM with 2 sheds. GPU lookup takes 39.35 seconds at 8.02 GB. Version 1 ANE+GPU lookup takes 25.63 seconds at 6.61 GB. The default ANE+GPU with 4-bit DFlash and BF16 KV takes 16.71 seconds at 7.83 GB peak RAM and decodes at 49.0 tokens per second mean." src="docs/assets/ornith-prefill-ladder-light.png" width="920">
</picture>

</div>

---

## What this is

This repository is a fork of [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark), which builds on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark). Upstream targets peak throughput on large Macs. This fork runs a coding agent (Pi in T3 Code, Claude Code) on a fanless **16 GB MacBook Air M4**, where memory capacity limits both decode speed and prompt caching.

The default model is [`ornith-ai/Ornith-1.5-9B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-9B-MLX-4bit). A coding agent sends roughly 7,500 tokens of system prompt and tool definitions on each turn. Startup prefill time, cache retention, and speculative decode throughput all determine how fast the session feels.

| Component | What it does | Source |
| :--- | :--- | :--- |
| **4-bit DFlash speculative decode** | Pairs the 5.04 GB target with 4-bit `ornith-ai/Ornith-1.5-9B-DFlash` (+0.73 GB) at `cap=7` and BF16 KV (`--kv-bits 0`). Short greedy decode rises from 20.03 to 48.98 tokens per second (2.45×). | [`src/mlx_dspark/load.py`](src/mlx_dspark/load.py), [`src/mlx_dspark/generate.py`](src/mlx_dspark/generate.py) |
| **ANE+GPU co-prefill (68 shapes)** | A zero-copy CoreML bridge runs fused SwiGLU MLP blocks, overlapped projections, and half of wide causal SDPA on the Neural Engine while Metal handles 4-bit tails and the other half of SDPA. Cold 7,493-token prefill drops from 44.59 s (GPU BF16) and 25.63 s (v1 ANE) to 16.71 s. | [`src/mlx_dspark/ane_prefill.py`](src/mlx_dspark/ane_prefill.py), [`native/ane_prefill/`](native/ane_prefill/), [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md) |
| **Prefix cache with SSD spill** | Keeps up to 6 conversations cached, with checkpoints every 8,192 tokens. Past 512 MB of RAM it spills them to disk and reloads them on demand. Each server owns a private spill directory, and a write or reload error falls back to RAM or a cache miss without failing the request. | [`src/mlx_dspark/prefix_cache.py`](src/mlx_dspark/prefix_cache.py) |
| **Memory guard** | Sheds cached state under macOS memory pressure before the model swaps to disk. A WARN shed waits for prefill to finish and keeps the checkpoint the next turn resumes from. A CRITICAL shed suspends ANE prefill for the session. | [`src/mlx_dspark/memory_guard.py`](src/mlx_dspark/memory_guard.py) |
| **Pool router** | Serves one endpoint (`:18128`) for OpenAI and Anthropic clients with prefix-sticky routing across workers. Keeps T3 Code's `models.json` (and optionally Pi's) synced with the loaded model. | [`apps/MLXMonitor/router/`](apps/MLXMonitor/router/) |
| **MLXMonitor HUD** | Native SwiftUI and AppKit menu bar app with live tok/s, prefill progress, GPU and RAM telemetry, a model switcher, Claude and agy usage limits, a T3 Code sessions view, and SSH stats for remote hosts. | [`apps/MLXMonitor/`](apps/MLXMonitor/) |
| **Installer, doctor, and upstream sync** | One-command setup, a live end-to-end check (`mlx-dspark-doctor`), and a daily sync job that applies safe upstream commits and skips commits touching protected files. | [`scripts/`](scripts/) |

---

## Quick start

### Prerequisites

| Requirement | Minimum | Notes |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon, 16 GB unified memory | Ornith uses 5.37 to 6.87 GB active and peaked at 7.83 GB offline across two agent turns |
| **macOS** | macOS 15 or newer for the server and router | `MLXMonitor.app` needs macOS 26 or newer. The installer skips it on older releases |
| **CLI tools** | `git`, [`uv`](https://docs.astral.sh/uv/), Xcode Command Line Tools | `clang++` builds `libane_mm.dylib` during install |

### One command

On a fresh Mac, this script checks the hardware, installs `uv` if missing, asks which model to start with (Ornith by default), installs all services, and runs a live check.

```bash
curl -fsSL https://raw.githubusercontent.com/Axvx1212/mlx-dspark/main/scripts/quickstart.sh | bash
```

Add `-s -- --yes` after `bash` to skip prompts and take the defaults.

> **Using a coding agent?** Clone the repo and ask it to run setup. [`AGENTS.md`](AGENTS.md) lists the install, model-switching, and verification commands.

### Manual install

```bash
git clone https://github.com/Axvx1212/mlx-dspark.git ~/.local/share/inkling-mlx/src/mlx-dspark
cd ~/.local/share/inkling-mlx/src/mlx-dspark
./scripts/install.sh --verify
```

The installer sets up five items.

- A Python 3.13 venv at `~/.local/share/inkling-mlx/venv` with `mlx-dspark` installed in editable mode.
- The ANE bridge `libane_mm.dylib`, compiled for this Mac.
- LaunchAgents for the worker (`:18129`), router (`:18128`), and `MLXMonitor.app`.
- The `mlx-dspark-doctor` and `mlx-dspark-upgrade` commands.
- A daily 04:15 upstream sync job.

The `inkling-mlx` paths and LaunchAgent labels come from earlier versions of this repo. They stay unchanged so existing installs keep working.

<details>
<summary><strong>All <code>install.sh</code> flags</strong></summary>

Each model gets its own defaults. Ornith uses the 16 GB configuration below. Other models use `dflash` mode, 2,048-token checkpoints, `high` reasoning effort, and no spill. Flags passed on the command line always win.

| Flag | Ornith default | Purpose |
| :--- | :--- | :--- |
| `--model <REPO>` | `ornith-ai/Ornith-1.5-9B-MLX-4bit` | Hugging Face repo or local MLX checkpoint (`safetensors` and MLX only, not GGUF) |
| `--mode <MODE>` | `dflash` | `auto`, `dspark`, `dflash`, `lookup`, or `baseline` |
| `--context-window <N>` | `65536` | Maximum context in tokens |
| `--kv-bits <0\|4\|8>` | `0` | Quantize the KV cache (`0` keeps BF16 fast fused SDPA) |
| `--prefix-cache-slots <N>` | `6` | Conversations kept in the prefix cache |
| `--prefix-cache-rungs <N>` | `8192` | Checkpoint the cache every N prompt tokens |
| `--prefix-cache-dir <DIR>` | `~/.cache/mlx_dspark/prefix_spill` | Directory for the SSD spill tier |
| `--prefix-cache-max-ram-mb <MB>` | `512` | Spill once the cache exceeds this RAM limit |
| `--no-spill` | off | Keep the prefix cache in RAM only |
| `--reasoning-effort <LVL>` | unset | `low`, `medium`, or `high` |
| `--verify` / `--wait` | off | Wait for download and warmup, then run `mlx-dspark-doctor` |
| `--wait-timeout <SEC>` | `900` | How long `--verify` waits |
| `--port <PORT>` / `--host <HOST>` | `18129` / `127.0.0.1` | Server address |
| `--offline` | off | Set `HF_HUB_OFFLINE=1` once weights are cached |
| `--sync-pi-agent` / `--no-sync-pi-agent` | unchanged | Also merge `inkling-local` into `~/.pi/agent/models.json`, or turn that off. With neither flag, reinstall keeps the current choice |
| `--no-router` / `--no-ui` / `--no-auto-upgrade` | off | Skip the router, `MLXMonitor.app`, or the daily upgrade job |
| `--precision <MODE>` | `qvgo8` | Inkling-2-Mini only, sets Turbo v3 precision |

Ornith also sets default sampling to temperature 0.6, top-p 0.95, and top-k 20 for requests that do not pass their own values.

</details>

### Verify

```bash
mlx-dspark-doctor               # 15-second end-to-end check with a live streamed prompt
mlx-dspark-doctor --wait 600    # wait for download or warmup first
mlx-dspark-doctor --json        # machine-readable report
```

`mlx-dspark-doctor` checks the hardware and MLX build, the worker `/health` response, the router, `MLXMonitor.app`, and one streamed chat request. It reports tokens per second and time to first token.

### Architecture

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-ornith-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-ornith-light.png">
  <img alt="Local runtime on a 16 GB MacBook Air M4. Clients connect to the pool router on port 18128, which routes to the mlx-dspark worker on port 18129 running Ornith-1.5-9B in 4-bit DFlash mode with BF16 KV cache, 68-shape fused ANE+GPU co-prefill, and a RAM-to-SSD prefix cache. MLXMonitor.app and the selective upgrader run beside it." src="docs/assets/architecture-ornith-light.png" width="920">
</picture>
</p>

---

## How it fits on 16 GB

An earlier setup paired Ornith with a 6.6 GB `dspark` drafter. On 16 GB that pushed peak RAM to 13.48 GB and caused the memory guard to evict the 7,500-token agent prefix between turns. Switching to `lookup` mode with 8-bit KV fixed memory pressure, yet left decode near 20 tokens per second and cold prefill near 26 seconds. The current defaults keep peak RAM under 8 GB while accelerating both prefill and decode by more than 1.5×.

1. **Four-bit DFlash drafting (`cap=7`).** `ornith-ai/Ornith-1.5-9B-DFlash` quantized to 4-bit adds only 0.73 GB over the 5.04 GB target, bringing startup active memory to 5.77 GB. Block truncation stops at 8 verified rows (`cap=7`), right before MLX's `M=9` quantized matmul cliff.
2. **BF16 KV cache (`--kv-bits 0`).** Ornith has 24 GatedDeltaNet layers and only 8 full-attention layers, so BF16 KV costs just 32 KB per token (240 MB at 7,493 tokens). Turning off `kv_bits=8` avoids `QuantizedKVCache`, which bypassed `mx.fast.scaled_dot_product_attention` and `multirow_attn` and slowed `M=8` verify by 27 to 62 percent between 8k and 28k context.
3. **Fused ANE+GPU co-prefill (68 shapes).** Compiled CoreML bundles run fused tiled SwiGLU MLP blocks (up to 7.79 TFLOPs), overlapped `in_proj_z` and `q_proj` projections, and half of wide causal SDPA on the Neural Engine. A custom `uint4` Metal kernel (`fast_deq4_fp16`) runs weight dequantization 2.17× faster than `mx.dequantize`, while Metal keeps native 4-bit GPU tails.
4. **SSD-backed prefix cache and memory guard.** Six conversation slots spill to a private disk directory past 512 MB of RAM and reload without losing exact logits (`spills=2`, `reloads=1`, `reuse=1299/1299` in testing).

Read the engineering log in [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md) or the full Next Chapter report in [`docs/reports/ornith-m4-optimization/ornith-m4-optimization.pdf`](docs/reports/ornith-m4-optimization/ornith-m4-optimization.pdf) (also available as an [HTML5 preview](docs/reports/ornith-m4-optimization/ornith-m4-optimization.html)).

---

## Benchmarks

Measured on a fanless **MacBook Air M4** (`Mac16,12`, 10-core CPU, 8-core GPU, 16-core ANE, 16 GB unified memory, macOS 27.0.1, `mlx 0.33.0`) with `ornith-ai/Ornith-1.5-9B-MLX-4bit`.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ornith-benchmark-gains-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ornith-benchmark-gains-light.png">
  <img alt="Paired horizontal bar chart comparing the previous Ornith lookup configuration against the new 4-bit DFlash and 68-shape ANE+GPU default across six decode workloads and three cold prefill workloads. Every benchmark gained between 1.53 times and 3.64 times." src="docs/assets/ornith-benchmark-gains-light.png" width="920">
</picture>
</p>

### Progression on a 7,493-token coding agent prompt

| Metric | Legacy `dspark` (6.6 GB) | GPU `lookup` | v1 ANE+GPU `lookup`, 8-bit KV | Default `dflash` 4-bit, BF16 KV, 68 shapes |
| :--- | ---: | ---: | ---: | ---: |
| Cold prefill, 7,493 tokens | 46.33 s | 39.35 s | 25.63 s (292.4 tok/s) | **16.71 s (448.4 tok/s)** |
| Short greedy decode mean | 28 to 44 tok/s | 21 to 25 tok/s | 20.03 tok/s | **48.98 tok/s (2.45×)** |
| Startup active RAM | 13.48 GB (peak) | 5.14 GB | 4.69 GB | **5.37 to 5.77 GB** |
| Peak RAM across two turns | 13.48 GB | 8.02 GB | 6.61 GB standalone, 7.83 GB live | **7.83 GB offline, 8.35 GB live** |
| Prefill KL vs GPU BF16 | exact | exact | 0.000096 | **0.000143 (0 NaN, top-5 match)** |
| Memory sheds (offline) | warn, 2 sheds | normal, 0 | normal, 0 | **normal, 0** |

The standalone GPU BF16 reference (`ref_logits_7493.npz`) took 44.59 s (168.0 tok/s). Cool 7,493-token runs with the new default finished in 16.71 s (run 2) and 17.06 s (run 3), which is 1.53× faster than v1 ANE+GPU and 2.67× faster than GPU BF16.

### Full workload breakdown

| Workload | Previous (`lookup`, `kv8`, 12 shapes) | Default (`dflash`, BF16 KV, 68 shapes) | Speedup |
| :--- | ---: | ---: | ---: |
| Short greedy mean (chat, code, math) | 20.03 tok/s | **48.98 tok/s** (34.69, 44.71, 67.55) | **2.45×** |
| Short sampled mean (T 0.6, p 0.95, k 20) | 20.17 tok/s | **45.06 tok/s** (32.25, 47.17, 55.75) | **2.23×** |
| Copy-edit greedy decode | 21.16 tok/s | **33.08 tok/s** (acc 3.75) | **1.56×** |
| Copy-edit sampled decode | 21.66 tok/s | **38.32 tok/s** (acc 4.74) | **1.77×** |
| Cold prefill, 3,216 tokens (cool) | 10.93 s (294.4 tok/s) | **7.13 s (451.3 tok/s)** | **1.53×** |
| Cold prefill, 7,493 tokens (cool) | 25.63 s (292.4 tok/s) | **16.71 s (448.4 tok/s)** | **1.53×** |
| Turn 2 warm decode (cool, reuse 7,492) | 21.80 tok/s (acc 1.59) | **33.40 tok/s** (acc 3.57, TTFT 0.65 s) | **1.53×** |
| Live coding cold prefill (`server.log`) | 14.17 s (227.0 tok/s, 3,216 tok) | **10.65 s (374.2 tok/s, 3,985 tok)** | **1.65×** |
| Live coding cold decode (`server.log`) | 18.3 tok/s | **34.0 tok/s** | **1.86×** |
| Live coding Turn 2 warm (`server.log`) | 18.4 tok/s | **40.2 tok/s** | **2.18×** |
| Live short smoke (`doctor.py`, 48 tok) | 19.4 tok/s | **70.6 tok/s** (6.00 tok/rd, TTFT 129 ms) | **3.64×** |

Round latency with BF16 KV and `cap=7` stays nearly flat across depth at thermal state 0. A draft plus verify round takes 87.80 ms at 512 tokens, 89.62 ms at 7,493 tokens, and 93.37 ms at 16,384 tokens. Back-to-back long prefills on the fanless MacBook Air can move `thermalState` from 0 to 1, which lowered the single-pass `after.json` Turn 2 and 16k tail numbers to 22.54 and 17.46 tokens per second.

See [`docs/reports/ornith-m4-optimization/ornith-m4-optimization.pdf`](docs/reports/ornith-m4-optimization/ornith-m4-optimization.pdf) for the full KV cache sweep, DFlash `cap` cliff ablation, ANE MLP bucket measurements, rejected experiments, and pipeline diagram.

---

## Connect a client

Point clients at the **router (`http://127.0.0.1:18128`)**. Run `curl -s http://127.0.0.1:18128/v1/models` to list active model IDs.

#### Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18128 claude
```

#### T3 Code and Pi

When the worker turns ready, the router merges an `inkling-local` provider into `~/.local/share/inkling-t3/agent/models.json`. That exposes `inkling-local/<model-id>` in T3 Code and T3-Voice. Other providers and manual keys stay untouched, and the router rewrites the file only when entries change. Models register as `anthropic-messages` so T3 Code can defer optional MCP tools.

To write the provider into Pi's `~/.pi/agent/models.json` as well, pass `--sync-pi-agent` to `install.sh`. Run `./apps/MLXMonitor/router/install_router.sh --dry-run` to inspect the plist without changing disk state.

#### `curl`

```bash
curl http://127.0.0.1:18128/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ornith-1.5-9B-MLX-4bit",
    "messages": [{"role": "user", "content": "Write a bash one-liner that lists the 10 largest files in a directory."}],
    "stream": true
  }'
```

#### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18128/v1", api_key="local")
stream = client.chat.completions.create(
    model="Ornith-1.5-9B-MLX-4bit",
    messages=[{"role": "user", "content": "Explain Python's GIL in two sentences."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## Switching models

- **Live hot-swap (keeps `:18129` up).** Use the model switcher in `MLXMonitor.app`, or post to `/admin/load`:

  ```bash
  curl -s http://127.0.0.1:18129/admin/load -H "Content-Type: application/json" \
    -d '{"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "dflash"}'
  ```

- **Persistent switch.** Re-run the installer with another model. It waits for the old GPU process to exit before bootstrapping the new plist:

  ```bash
  ./scripts/install.sh --model mlx-community/Qwen3-8B-8bit --verify
  ```

| Model | Repo | Active RAM | Mode | Notes |
| :--- | :--- | ---: | :--- | :--- |
| **Ornith-1.5-9B (4-bit)** | `ornith-ai/Ornith-1.5-9B-MLX-4bit` | ~5.8 GB | `dflash` | Default, BF16 KV, 68-shape ANE+GPU co-prefill |
| Qwen3-8B (8-bit) | `mlx-community/Qwen3-8B-8bit` | ~9 GB | `dflash` | |
| Qwen3-14B (8-bit) | `mlx-community/Qwen3-14B-8bit` | ~15 GB | `dflash` | 24 GB+ Macs |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | ~21 GB | `dflash` | 32 GB+ Macs, see [Inkling-2-Mini](#inkling-2-mini-on-32-gb-macs) |

Other MLX checkpoints work too. Drafter mappings live in [`src/mlx_dspark/load.py`](src/mlx_dspark/load.py).

---

## Tuning

### Prefix cache SSD spill

SSD spilling is on by default for Ornith (`--prefix-cache-dir`, `--prefix-cache-max-ram-mb 512`).

- Each worker writes only inside its own `pc-<pid>-<random>` directory (mode `0700`) and deletes it on exit. Next startup cleans directories left by crashed workers.
- A full disk or missing directory never fails a request. Conversations stay in RAM and spilling pauses for 60 seconds.
- `/metrics` reports spill, reload, and failure counts under `prefix_cache.spill`.

### ANE+GPU co-prefill

The worker loads the ANE engine when `src/mlx_dspark/libane_mm.dylib` exists. `install.sh` builds it automatically. Rebuild it manually with:

```bash
"$HOME/.local/share/inkling-mlx/venv/bin/python" native/ane_prefill/build.py
```

On first load of each model, a probe times the widest layer and caches the speedup. ANE prefill turns on when gain is at least 1.15×. Set `MLX_DSPARK_ANE_PREFILL=force` in the server plist to skip the probe. Larger GPUs (Max, Ultra) stay on GPU prefill.

---

## MLXMonitor UI

`MLXMonitor.app` (`~/.local/share/inkling-mlx/MLXMonitor.app`) shows a status readout in the menu bar and opens a Liquid Glass popover when clicked or pinned.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlxmonitor-showcase-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/mlxmonitor-showcase-light.png">
  <img alt="MLXMonitor menu bar HUD showing live 4-bit DFlash inference for Ornith-1.5-9B-MLX-4bit on a 16 GB MacBook Air M4 with 49.0 tok/s, 7 draft acceptance pips, 68-shape ANE+GPU co-prefill progress, M4 GPU trace, unified memory, and the Claude query snippet drawer." src="docs/assets/mlxmonitor-showcase-light.png" width="920">
</picture>
</p>

<p align="center">
  <img src="docs/assets/mlxmonitor-live.gif" alt="Animated walkthrough of MLXMonitor.app running Ornith-1.5-9B-MLX-4bit on a 16 GB MacBook Air M4 through idle, cold 7.5k ANE+GPU prefill, live 4-bit DFlash decoding, and the Claude snippet drawer." width="440">
</p>
<p align="center"><sub><i>Rendered for Ornith-1.5-9B-MLX-4bit on a fanless 16 GB MacBook Air M4. The Fans row is hidden on fanless Air models.</i></sub></p>

| View | What you see or do |
| :--- | :--- |
| **Menu bar readout** | Resident memory when idle (`MLX 6G`), live tok/s during decode, `pf 78%` during prefill, pool total with parallel replicas, load progress, and stopped state |
| **Live telemetry** | Scrubbable tok/s curve, draft acceptance per round, GPU utilization or power, and unified memory |
| **Verify** | The shield button sends a streamed prompt and prints tok/s and TTFT |
| **Model switcher** | Hot-swap presets and cached checkpoints with RAM-fit hints, or load any `org/repo`. Ornith is the default preset. Inkling-2-Mini hides below 32 GB |
| **Query snippets** | Copy ready-to-run `curl`, Python, URL, or Claude Code commands |
| **`+ Parallel`** | Launch another replica on `:18130+` when free RAM covers the loaded model and memory pressure is normal |
| **Controls** | Compact or Detailed density, Pin floating window, Eject weights, Restart, open log, and Quit. Fanless Airs hide the Fans row |

### Usage, sessions, and remote hosts

The top host bar switches between **This Mac** and reachable `~/.ssh/config` aliases. These views poll only while the popover is open.

| View | What it shows |
| :--- | :--- |
| **Usage** | Claude Code limits from `claude -p /usage` (local, zero tokens) and agy limits from `agy usage --json`, displayed as percent left with pace and reset countdown every 5 minutes. Low (30 percent or less) and near-limit (10 percent or less) bars carry text labels |
| **Sessions view** | T3 Code in-flight runs and threads waiting on subagents, read from `statev2.sqlite` in read-only mode every 3 seconds |
| **Remote host cards** | CPU percent, load, and iGPU traces, plus Jellyfin streaming rate when Jellyfin runs on that host. Probed over `ssh -o BatchMode=yes` every 2 to 120 seconds (default 5 seconds) |

Choose which SSH aliases appear:

```bash
defaults write local.inkling-mlx.monitor mlxMonitor.remoteHosts -array myserver another-host
```

Rebuild and restart the app without touching the worker with `./apps/MLXMonitor/build_app.sh`.

---

## Inkling-2-Mini on 32 GB+ Macs

The Turbo v3 stack from `tranquilo12/mlx-dspark` still ships in this repo. It includes native C++/Metal MegaMoE v3 kernels, `qvgo8` mixed precision, a GPU sampled tree, and the DFlash 2 drafter, measured at 113 tokens per second on an M3 Max. It needs roughly 21 GB of active RAM, so it is optional rather than default.

```bash
brew install cmake    # builds the native MegaMoE kernels
./scripts/install.sh --model thinkingmachines/Inkling-2-Mini --verify
```

The kernels, benchmarks, and quality gates live in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).

---

## Upstream sync

`mlx-dspark-upgrade` (daily at 04:15) and [`.github/workflows/upstream-sync.yml`](.github/workflows/upstream-sync.yml) read [`.local-upgrade-policy.json`](.local-upgrade-policy.json). Each commit from `ARahim3/mlx-dspark` runs inside a temporary worktree. Safe commits apply automatically. Commits that touch protected or locally owned files stay skipped for review.

```bash
mlx-dspark-upgrade --check                     # dry run
mlx-dspark-upgrade --apply                     # apply safe commits, verify, restart
mlx-dspark-upgrade --inspect <SHA>             # inspect a skipped commit
mlx-dspark-upgrade --apply --allow-commit SHA  # apply a skipped commit after review
mlx-dspark-upgrade --status                    # branch, MLX version, history, /health
mlx-dspark-upgrade --rollback                  # return to latest pre-upgrade tag
mlx-dspark-upgrade --rebuild-native            # rebuild native code after an MLX update
```

### Paths

| Role | Path or endpoint |
| :--- | :--- |
| Python venv (editable install) | `~/.local/share/inkling-mlx/venv` |
| Menu bar app | `~/.local/share/inkling-mlx/MLXMonitor.app` |
| LaunchAgents | `~/Library/LaunchAgents/local.inkling-mlx{,.router,.monitor,.upgrade}.plist` |
| Router | `http://127.0.0.1:18128` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`) |
| Server and parallel replicas | `http://127.0.0.1:18129` and `:18130+` |
| Prefix cache spill | `~/.cache/mlx_dspark/prefix_spill` |
| ANE bridge (built locally, gitignored) | `src/mlx_dspark/libane_mm.dylib` |
| Compiled ANE models (68 bundles, 1.3 MB) | `src/mlx_dspark/data/ane_models/` |
| Logs | `~/.local/share/inkling-mlx/{server,router,monitor,upgrade-launchd}.log` |

---

## Troubleshooting

<details>
<summary><strong>The server log says <code>prefill ANE+GPU: off</code></strong></summary>

The startup probe measured under 1.15× on this chip, the model lacks compiled ANE shapes, or `libane_mm.dylib` is missing. Rebuild the bridge with `native/ane_prefill/build.py`, or set `MLX_DSPARK_ANE_PREFILL=force` in the server plist to skip the probe.

</details>

<details>
<summary><strong>Every agent turn re-prefills the whole prompt</strong></summary>

Check `/health` for `memory_guard` sheds and inspect `server.log` for spill errors. Close heavy desktop apps, keep SSD spill enabled, and keep Ornith on its default 4-bit `Ornith-1.5-9B-DFlash` drafter (+0.73 GB) rather than loading the legacy 6.6 GB `dspark` drafter.

</details>

<details>
<summary><strong><code>launchctl bootstrap</code> error 5 when switching models</strong></summary>

A GPU process can take a few seconds to release memory after `launchctl bootout`. `install.sh` waits automatically. When switching manually, wait until `launchctl print "gui/$(id -u)/local.inkling-mlx"` fails before calling `bootstrap`.

</details>

<details>
<summary><strong><code>MLXMonitor.app</code> was skipped during install</strong></summary>

`MLXMonitor.app` requires macOS 26 and Swift 6.2 or newer. On older macOS releases the installer still sets up the server and router.

</details>

<details>
<summary><strong>No remote hosts in the HUD host menu</strong></summary>

The menu lists only aliases present in `~/.ssh/config`, configured in `mlxMonitor.remoteHosts`, and answering `ssh -o BatchMode=yes` without a password prompt. Test connectivity with `ssh -o BatchMode=yes <alias> true`.

</details>

<details>
<summary><strong><code>mlx-dspark-upgrade</code> refuses to run</strong></summary>

It requires a clean git working tree. Commit or stash local changes first.

</details>

---

## Uninstall

```bash
# Stop and remove the server, monitor, and upgrade LaunchAgents, keeping venv and logs
./scripts/uninstall.sh

# Remove the router too
launchctl bootout "gui/$(id -u)/local.inkling-mlx.router" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"

# Delete everything under ~/.local/share/inkling-mlx, including venv, logs, and MLXMonitor.app
./scripts/uninstall.sh --purge
```

---

## Credits

- Forked from [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark) (Turbo v3, MLXMonitor, router), which builds on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark). MIT license, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Turbo v3 research and quality gates live in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).
