<div align="center">

# mlx-dspark · Turbo v3 + MLXMonitor Edition

**113+ tok/s speculative decoding on Apple Silicon: native C++/Metal MegaMoE v3, lossless GPU sampled trees, ANE+GPU co-prefill for 16 GB Macs, an SSD-backed prefix cache, a Liquid Glass macOS menu bar HUD, and selective daily upstream sync.**

<p>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/M3_Max_Decode-113.05_tok%2Fs-0969da?style=flat-square&labelColor=1f2328" alt="113.05 tok/s on M3 Max"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Apple_Silicon-M1_%E2%80%93_M4-3d444d?style=flat-square&labelColor=1f2328" alt="Apple Silicon M1-M4"></a>
  <a href="#16-gb-macs-ornith-159b-with-anegpu-co-prefill"><img src="https://img.shields.io/badge/16_GB_Air-ANE%2BGPU_prefill_1.44%C3%97-3d444d?style=flat-square&labelColor=1f2328" alt="ANE+GPU co-prefill 1.44x on a 16 GB MacBook Air"></a>
  <a href="#mlxmonitor-ui"><img src="https://img.shields.io/badge/MLXMonitor-macOS_26%2B_SwiftUI-3d444d?style=flat-square&labelColor=1f2328" alt="MLXMonitor macOS 26+ SwiftUI"></a>
  <a href="#running-models-and-clients"><img src="https://img.shields.io/badge/APIs-OpenAI_%2B_Anthropic-3d444d?style=flat-square&labelColor=1f2328" alt="OpenAI and Anthropic APIs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3d444d?style=flat-square&labelColor=1f2328" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#mlxmonitor-ui">MLXMonitor UI</a> &nbsp;·&nbsp;
  <a href="#running-models-and-clients">Run a Model</a> &nbsp;·&nbsp;
  <a href="#verified-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#whats-in-this-fork">Turbo v3 Stack</a> &nbsp;·&nbsp;
  <a href="#selective-upstream-sync">Auto-Sync</a> &nbsp;·&nbsp;
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/throughput-ladder-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/throughput-ladder-light.png">
  <img alt="Inkling-2-Mini Throughput Ladder on Apple M3 Max: 29.82 tok/s GGUF and 30.20 tok/s Stock MLX up to 113.05 tok/s Greedy and 105.60 tok/s Sampled with Turbo v3" src="docs/assets/throughput-ladder-light.png" width="920">
</picture>

</div>

---

## What's in This Fork

A performance-focused fork of [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark), itself a fork of [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark), for Apple Silicon. The Turbo v3 kernels are backed by reproducible benchmarks, 4-tier quality gates, a 3-part SHA-256-locked monograph, and a 3D Metal kernel explorer in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments). This fork adds ANE+GPU co-prefill, an SSD spill tier for the prefix cache, a safer memory guard, and usage, session and remote-host views in the HUD. See [`CHANGELOG.md`](CHANGELOG.md) under *Unreleased* for the full list.

| Component | Key Capabilities | Source |
| :--- | :--- | :--- |
| **Turbo v3 Kernels & Native `MegaMoESConvOp`** | Single-primitive C++/Metal `MegaMoESConvOp v3` sharing one L2-resident scratch buffer across all 48 Inkling-2-Mini layer visits (`max_abs = 0.0` bit-exact), `qvgo8` mixed precision (`K` protected in BF16), shared 8-bit `lm_head` (`−521 MB` RAM), GPU cumulative D-Cut, and `49,152`-row empirical FR-Spec shortlist (`+1.74%` paired gain) | [`src/mlx_dspark/inkling_turbo.py`](src/mlx_dspark/inkling_turbo.py) · [`native/turbo_moe/`](native/turbo_moe/) |
| **Lossless One-Sync GPU Sampled Tree (`T > 0`)** | Adaptive without-replacement Sequoia tree compiled via `@mx.compile`, overlapped with verify graph build via `mx.async_eval`, verified with sparse `[W, K]` residual tracking (`χ² = 32.36` on `df = 31`, stock-NLL `z = 0.05`) | [`src/mlx_dspark/tree_sampling.py`](src/mlx_dspark/tree_sampling.py) |
| **ANE+GPU Hybrid Co-Prefill** | Zero-copy CoreML bridge that runs part of each wide prefill matmul on the Neural Engine while the GPU takes the rest. A one-time probe turns it on only where it is at least `1.15×` faster on the chip. It was measured on a base M4, and Max/Ultra GPUs are expected to stay on GPU prefill. Cold 7,493-token TTFT on a 16 GB M4 Air: `39.35 s → 27.28 s` | [`src/mlx_dspark/ane_prefill.py`](src/mlx_dspark/ane_prefill.py) · [`native/ane_prefill/`](native/ane_prefill/) · [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md) |
| **Prefix Cache SSD Spill & Memory Guard** | Optional L2 tier that spills cached conversations to disk and reloads them instead of re-prefilling. Each server keeps its own private spill directory, a failed write or reload falls back to RAM or a cache miss, and a memory shed keeps the rungs the next turn needs | [`src/mlx_dspark/prefix_cache.py`](src/mlx_dspark/prefix_cache.py) · [`src/mlx_dspark/memory_guard.py`](src/mlx_dspark/memory_guard.py) |
| **MLXMonitor macOS Menu Bar HUD** | Native SwiftUI + AppKit Liquid Glass two-tile popover and pure typographic menu bar readout (`● MLX 21G`, `● 113 t/s`, `● 2× 214 t/s`), live TPS trace, draft acceptance pips, GPU power/utilization chart, one-click Verify, inline Model Switcher, `+ Parallel` spawning, snippet copy, Claude/agy usage limits, a T3 Code sessions strip, and stats for remote hosts over SSH | [`apps/MLXMonitor/`](apps/MLXMonitor/) |
| **Zero-Prereq Quickstart & Doctor** | One-liner MacBook bootstrap (`quickstart.sh`), unified installer (`install.sh`), prefix-sticky `:18128` Pool Router, 15-second live inference validator (`mlx-dspark-doctor`), portable [`AGENTS.md`](AGENTS.md), and daily selective upstream sync | [`scripts/quickstart.sh`](scripts/quickstart.sh) · [`scripts/doctor.py`](scripts/doctor.py) · [`apps/MLXMonitor/router/`](apps/MLXMonitor/router/) |

---

## Quick Start

Go from a fresh Apple Silicon MacBook to a running `113 tok/s` local OpenAI/Anthropic server and macOS menu bar HUD in under three minutes.

### Prerequisites

| Requirement | Minimum | Recommended | Notes |
| :--- | :--- | :--- | :--- |
| **Hardware** | Apple Silicon (M1 / M2 / M3 / M4) | M3 Max / M4 Max (30–40 GPU cores) | Metal unified memory architecture |
| **Unified Memory** | `16 GB` (Ornith-1.5-9B 4-bit or Qwen3-8B 8-bit) · `32 GB` for Inkling-2-Mini (`~21 GB` active) | `64–128 GB` (`2+` parallel replicas) | Spawning `+ Parallel` needs room for another replica (`≥ 26 GB` free for Inkling-2-Mini) |
| **macOS** | macOS 15+ (server + router) | **macOS 26+** (includes `MLXMonitor.app`) | Older macOS skips the Swift 6.2 Liquid Glass HUD cleanly |
| **CLI Tools** | `git`, [`uv`](https://docs.astral.sh/uv/), Xcode Command Line Tools | + `cmake` (`brew install uv cmake`) | `cmake` builds native C++/Metal `_inkling_turbo_moe`; Python fused fallback runs if absent |

### One-Command MacBook Kickstart (Recommended)

Works on a fresh Apple Silicon MacBook — checks RAM & Xcode CLT, installs `uv` and `cmake` if missing, offers a RAM-aware model picker, installs the server (`:18129`), Pool Router (`:18128`), `MLXMonitor.app`, and `mlx-dspark-doctor`, streams live download/warmup progress, and runs a 15-second live streaming verification check:

```bash
curl -fsSL https://raw.githubusercontent.com/Axvx1212/mlx-dspark/main/scripts/quickstart.sh | bash
```

> **Using an AI coding agent (Claude Code, T3 Code, Cursor, Codex)?** Clone this repo and ask your agent to set it up — [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md) contain the complete portable installation, model-switching, and verification playbook.

<details>
<summary><strong>Manual / non-interactive install &amp; all <code>install.sh</code> flags</strong></summary>

```bash
git clone https://github.com/Axvx1212/mlx-dspark.git ~/.local/share/inkling-mlx/src/mlx-dspark
cd ~/.local/share/inkling-mlx/src/mlx-dspark
./scripts/install.sh --verify
```

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--model <REPO>` | `thinkingmachines/Inkling-2-Mini` | Hugging Face repo or local MLX checkpoint (e.g. `OpenUncensored/Inkling-2-Mini-Uncensored`) |
| `--precision <MODE>` | `qvgo8` | `qvgo8` (Turbo v3 default), `head8` (only `lm_head` 8-bit), or `bf16` (strict released weights) |
| `--verify` / `--wait` | off | Stream download/warmup progress until ready and run `mlx-dspark-doctor` live smoke gate |
| `--wait-timeout <SEC>` | — | How long `--verify` waits for the download and warmup |
| `--port <PORT>` | `18129` | Primary server port |
| `--host <HOST>` | `127.0.0.1` | Bind address |
| `--context-window <N>` | `65536` | Maximum context window tokens |
| `--reasoning-effort <LVL>` | `high` | Reasoning effort (`low`, `medium`, `high`) |
| `--offline` | off | Sets `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1` when weights are already cached |
| `--no-router` | off | Skip installing the `:18128` Pool Router LaunchAgent |
| `--sync-pi-agent` / `--no-sync-pi-agent` | unchanged | Also merge the `inkling-local` provider into Pi's `~/.pi/agent/models.json`, or stop doing so. With neither flag, a reinstall keeps the current choice |
| `--no-ui` | off | Installs the server only without building `MLXMonitor.app` |
| `--no-auto-upgrade` | off | Skips installing the daily `04:15` selective upstream upgrade LaunchAgent |

</details>

### Verify Anytime with `mlx-dspark-doctor`

`install.sh` installs the `mlx-dspark-doctor` CLI (`~/.local/bin/mlx-dspark-doctor`), which verifies hardware/MLX ABI, `:18129/health` Turbo v3 invariants (`qvgo8`, `mega_moe_v3`, `49k` FR-Spec), `:18128` Pool Router discovery, `MLXMonitor.app`, and streams a live prompt reporting real `tok/s` and TTFT:

```bash
mlx-dspark-doctor               # Fast 15-second end-to-end live gate
mlx-dspark-doctor --wait 600    # Wait for in-flight download/warmup, then verify
mlx-dspark-doctor --json        # Machine-readable status report
```

### Local Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-spine-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-spine-light.png">
    <img alt="Local Apple Silicon Runtime Architecture: Clients connect to Pool Router on :18128, routing to Primary mlx-dspark worker on :18129 and on-demand Parallel replicas on :18130+, monitored by MLXMonitor.app and maintained by Selective Upgrader" src="docs/assets/architecture-spine-light.png" width="920">
  </picture>
</p>

---

## MLXMonitor UI

`MLXMonitor.app` (`~/.local/share/inkling-mlx/MLXMonitor.app`, LaunchAgent `local.inkling-mlx.monitor`) renders a zero-SwiftUI AppKit status bar readout at idle and opens a frosted Liquid Glass two-tile popover when clicked or pinned floating on screen.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlxmonitor-showcase-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mlxmonitor-showcase-light.png">
    <img alt="MLXMonitor macOS Menu Bar UI showing Live Turbo v3 Detailed HUD on the left (113.1 t/s, draft pips 4.1/6, 2x2 engine spec grid, M3 Max GPU trace, Unified Memory bar) and 2x Parallel Pool with One-Click Query Snippets on the right" src="docs/assets/mlxmonitor-showcase-light.png" width="920">
  </picture>
</p>

<br>

<p align="center">
  <img src="docs/assets/mlxmonitor-live.gif" alt="Animated walkthrough of MLXMonitor.app: idle ready state, prompt prefill progress, live Turbo v3 speculative decoding at 113 t/s with animated draft pips and GPU trace, and one-click curl and Claude Code snippet drawer" width="440">
</p>
<p align="center"><sub><i>Live inference lifecycle in <code>MLXMonitor.app</code>: idle ready → prompt prefill → live Turbo v3 streaming with draft acceptance pips → one-click <code>curl</code> / <code>Claude</code> snippet drawer.</i></sub></p>

### Menu Bar States & Controls

| Surface | What You See / Do |
| :--- | :--- |
| **Menu Bar Readout** | `● MLX 21G` (ready idle) · `● 113 t/s` (live decode) · `● pf 78%` (prefilling) · `● 2× 214 t/s` (parallel pool) · `● MLX 64%` (downloading / loading) · `○ MLX` (stopped) |
| **Live Telemetry & Pips** | Real-time scrubbable `t/s` curve, per-round speculative `DRAFT` acceptance pips (`4.1 / 6`), and Apple Silicon GPU utilization (`%`) or power (`W`) trace |
| **One-Click Live Verify** | Click the shield icon (`checkmark.shield`) on any ready instance to run a real streaming prompt and show live verified `tok/s`, TTFT, and Turbo v3 status in the HUD banner |
| **Inline Model Switcher** | Click the switch icon (`arrow.left.arrow.right`) to hot-swap between curated/cached MLX checkpoints (with RAM-fit indicators) or load any custom `org/repo` directly via `/admin/load`, with live download progress and cancel support. The default preset is Ornith-1.5-9B, and Inkling-2-Mini is hidden on Macs under 32 GB |
| **One-Click Query Snippets** | Click the copy icon on any instance to reveal and copy ready-to-run **`curl`**, **`Python`**, **`URL`**, or **`Claude`** (`ANTHROPIC_BASE_URL`) snippets |
| **`+ Parallel` Spawning** | Launches an independent replica on `:18130+`, gated on free RAM for the loaded model and normal memory pressure; auto-joins `:18128` and arms the multi-replica fan guard (the Fans row is hidden on fanless MacBook Airs) |
| **Instance & HUD Controls** | `Compact / Detailed` density toggle (reveals 2×2 drafter/context/kernel/cache grid), `Pin` floating HUD window, `Eject` (unload weights, free RAM), `Restart`, open server log, and `Quit` |

### Usage, Sessions & Remote Hosts

The host bar at the top of the popover switches between **This Mac** and any reachable `~/.ssh/config` alias. These views poll only while the popover is open.

| View | What It Shows |
| :--- | :--- |
| **Usage Button & View** | Claude Code limits from `claude -p /usage` (a local command that spends no tokens) and agy limits from `agy usage --json`, as `% left` with pace and reset countdown, refreshed every 5 minutes. Low (`≤ 30%`) and near-limit (`≤ 10%`) limits are labelled, not just coloured |
| **Sessions Strip** | T3 Code's in-flight runs and threads waiting on subagents, read from its `statev2.sqlite` in read-only mode every 3 s |
| **Remote Host Cards** | CPU %, load and iGPU traces, plus a Jellyfin card with its streaming rate when the host runs Jellyfin. Hosts are probed over `ssh -o BatchMode=yes` every 2–120 s (default 5 s, set on the host's system card) |

Choose which SSH aliases appear with:

```bash
defaults write local.inkling-mlx.monitor mlxMonitor.remoteHosts -array myserver another-host
```

Rebuild or restart `MLXMonitor.app` independently without interrupting the inference server:

```bash
./apps/MLXMonitor/build_app.sh
```

---

## Running Models and Clients

Point clients at the **Pool Router (`http://127.0.0.1:18128`)** so requests automatically track active models, warm prefix caches, and parallel replicas.

### Supported Models

| Model | Hugging Face Repo | Active RAM | Turbo v3 + DFlash 2 | Notes |
| :--- | :--- | ---: | :---: | :--- |
| **Inkling-2-Mini (Base)** | `thinkingmachines/Inkling-2-Mini` | `~21 GB` | Yes | Default installed by `install.sh`; auto-pairs with `incoai/Inkling-2-Mini-DFlash2` |
| **Inkling-2-Mini (Abliterated)** | `OpenUncensored/Inkling-2-Mini-Uncensored` | `~21 GB` | Yes | Identical native `modelopt` layout (`1,244` tensors); runs full Turbo v3 + `DFlash 2` |
| **Ornith-1.5-9B (4-bit)** | `ornith-ai/Ornith-1.5-9B-MLX-4bit` | `~5.5 GB` | Lookup drafting | Default MLXMonitor preset and the 16 GB setup: run it in `lookup` mode with ANE+GPU co-prefill (see [16 GB Macs](#16-gb-macs-ornith-159b-with-anegpu-co-prefill)) |
| **Other MLX Registry Models** | e.g. `mlx-community/Qwen3.8-27B-4bit`, `mlx-community/Qwen3-14B-8bit`, `mlx-community/gemma-4-12B-it-8bit`, `LiquidAI/LFM2.5-8B-A1B-MLX-bf16` | Varies | Auto-paired drafter | Auto-resolves DFlash 2 / DSpark drafters from [`src/mlx_dspark/load.py`](src/mlx_dspark/load.py) (`safetensors`/MLX only — not GGUF) |

### Switching Models Cleanly

- **Live hot-swap (keeps `:18129` alive):** Open the **Switch Model** drawer inside `MLXMonitor.app` (`arrow.left.arrow.right`) to switch or download models with live progress.
- **Persistent LaunchAgent switch:** `./scripts/install.sh` automatically waits for the old GPU process to unload before starting the new model:

```bash
# Example: switch to the abliterated Inkling-2-Mini checkpoint (add --offline once cached)
./scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored --verify
```

- **Ornith-1.5-9B on a 16 GB Mac:** `install.sh` always installs the server in `dflash` mode. Load Ornith in `lookup` mode live, or change `--mode` in `~/Library/LaunchAgents/local.inkling-mlx.plist` to make it stick:

```bash
curl -s http://127.0.0.1:18129/admin/load -H "Content-Type: application/json" \
  -d '{"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "lookup"}'
```

### Connect Your Client

#### `curl` (OpenAI Chat Completions · Streaming)

```bash
curl http://127.0.0.1:18128/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain why keeping K in BF16 prevents attention routing flips."}],
    "stream": true
  }'
```

*(Check `curl -s http://127.0.0.1:18128/v1/models` if you loaded another checkpoint such as `Inkling-2-Mini-Uncensored`.)*

#### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18128/v1", api_key="local")
stream = client.chat.completions.create(
    model="Inkling-2-Mini",
    messages=[{"role": "user", "content": "Write a minimal Metal reduction kernel."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

#### Claude Code (Native Anthropic `/v1/messages` API)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18128 claude
```

#### T3 Code / T3-Voice (`Inkling Local`)

Once `local.inkling-mlx.router` is running on `:18128`, it merges an `inkling-local` provider into `~/.local/share/inkling-t3/agent/models.json` with every ready model ID, so `inkling-local/<model-id>` appears immediately in T3 Code and T3-Voice. Other providers and hand-added keys in the file are kept, and the file is only rewritten when something changes. Models are listed as `anthropic-messages`, so T3 Code can defer optional MCP tools.

To also add the provider to Pi's own `~/.pi/agent/models.json`, install with `--sync-pi-agent` (or set `MLX_ROUTER_SYNC_PI_AGENT=1`). `./apps/MLXMonitor/router/install_router.sh --dry-run` prints the router's plist without changing anything.

### Runtime Environment Overrides

Toggle precision or features without reinstalling (set inside `~/Library/LaunchAgents/local.inkling-mlx.plist` and restart `local.inkling-mlx`):

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `MLX_DSPARK_INKLING_TURBO` | `1` (default) / `0` | Enable or disable Turbo Metal kernels and `MegaMoESConvOp v3` |
| `MLX_DSPARK_INKLING_TURBO_PRECISION` | `qvgo8` (default) / `head8` / `bf16` | Select Candidate C (`qvgo8`), Candidate B (`head8`), or strict released `bf16` |
| `MLX_DSPARK_SAMPLED_TREE` | `1` (default) / `0` | Enable or disable lossless One-Sync GPU Sampled Tree at `T > 0` |
| `MLX_DSPARK_ANE_PREFILL` | unset (default) / `force` | ANE+GPU co-prefill turns on when its one-time probe measures `≥ 1.15×`; `force` skips the probe |

### Prefix Cache SSD Spill

Add these `serve` flags to the plist to let the prefix cache spill to disk once it outgrows a RAM budget. A spilled conversation is reloaded from SSD instead of being prefilled again:

| Flag | Default | Effect |
| :--- | :--- | :--- |
| `--prefix-cache-dir <DIR>` | off | Directory for the L2 SSD tier. Each server writes only in its own `pc-<pid>-<random>` subdirectory (mode `0700`) and removes it on exit. Directories left by crashed servers are cleaned up at the next start |
| `--prefix-cache-max-ram-mb <MB>` | `0` (never spill) | Spill once the cache holds more than this much RAM |

`/metrics` counts every spill, reload and failure under `prefix_cache.spill`. A full disk or a missing directory never fails a request: the conversation stays in RAM and spilling pauses for a minute.

### ANE+GPU Co-Prefill

When `src/mlx_dspark/libane_mm.dylib` is present, the server splits each wide prefill matmul between the Neural Engine and the GPU. The dylib is gitignored; build it with:

```bash
"$HOME/.local/share/inkling-mlx/venv/bin/python" native/ane_prefill/build.py
```

The 12 compiled CoreML bundles cover models with hidden size `4096` and intermediate size `12288`, such as Ornith-1.5-9B. Other shapes, including Inkling-2-Mini (`2048`), fall back to normal GPU prefill. The ANE computes in FP16, so prefill is close to but not bit-identical with GPU BF16 (KL `0.000131`, same top-5 tokens). A CRITICAL memory shed suspends ANE for the session. See [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md) for the trade-offs and rejected experiments.

---

## Verified Benchmarks

Measured on **Apple M3 Max** (16-core CPU, 40-core GPU, 128 GB unified memory, AC power, quiet host) with `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2` (`256`-token 4-prompt mean). Full raw runs, 3-part SHA-256-locked papers, and an interactive 3D Metal kernel explorer live in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).

| Configuration | `T = 0` Mean | `T = 0` Chat | `T = 1` Mean | Round Time (`T = 0`) | 4-Tier Quality Gate (vs Stock `bf16`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Unsloth GGUF (`llama.cpp b12629` + `ngram-mod`) | `29.82 tok/s` | — | `26.48 tok/s` | — | Reference GGUF |
| Stock MLX (`bf16`, no drafter) | `30.20 tok/s` | — | `30.21 tok/s` | `33.13 ms` | Exact baseline |
| Fused Metal + DFlash 2 (upstream `v0.21.3` `bf16`) | `96.52 tok/s` | `70.8 tok/s` | `80.69 tok/s` | `45.92 ms` | Tiers 1–3 PASS (`20/22` Tier 4) |
| **Turbo v1 · Candidate C** (`qvgo8` + MegaMoE + Tree) | `105.98 tok/s` | `84.63 tok/s` | `92.48 tok/s` | `40.39 ms` | **4/4 PASS** (`KL=0.00239`, `0` large, `22/22` T4) |
| **Turbo v3 (`qvgo8` + MegaMoE v3 + D-Cut)** | **`113.05 tok/s`** | **`93.82 tok/s`** | **`105.60 tok/s`** | **`35.48 ms`** | **4/4 PASS** (`KL≤0.00242`, `PPL≤0.262%`, `22/22` T4) |
| **+ `49k` Empirical FR-Spec Shortlist (Default)** | **`+1.74%`** | **`+5.37%` ext `T=1`** | **`[+1.17%, +2.30%]` ABBA** | `−25%` sub-head | **PASS** (`92.68%` vs `76.60%` chat top-16 match) |

### 16 GB Macs: Ornith-1.5-9B with ANE+GPU Co-Prefill

Measured on a fanless **MacBook Air M4** (10-core CPU, 8-core GPU, 16 GB) with `ornith-ai/Ornith-1.5-9B-MLX-4bit`. Each turn sends a 7,000–7,500-token agent system prompt, as the Pi coding agent in T3 Code does. Full numbers are in [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md).

| Metric | `dspark` mode (6.6 GB drafter) | GPU `lookup` mode | **ANE+GPU `lookup` mode** |
| :--- | ---: | ---: | ---: |
| Cold TTFT, 7,493 tokens | `46.33 s` | `39.35 s` | **`27.28 s`** |
| Peak RAM across two turns | `13.48 GB` | `8.02 GB` | **`7.83 GB`** |
| Memory pressure / cache sheds | warn, 2 sheds | normal, 0 | **normal, 0** |
| Warm TTFT on a prefix hit | `0.99 s` | `0.88 s` | `1.09 s` |
| Decode | `28–44 tok/s` | `21–25 tok/s` | `21–24 tok/s` |

Dropping the drafter costs decode speed but keeps the 7,500-token prefix cache from being evicted, which had forced cold re-prefills of about 60 s.

> **Why `k_proj` stays BF16 (`qvgo8`):** Quantizing attention keys (`k_proj`) to 8-bit spiked position-4 KL divergence by `14.9×` and flipped next-token choices. Keeping `K`, `R`, and `Sink` in BF16 while packing `Q, V, Gate, O` at 8-bit `gs32` delivers the bandwidth win while passing all 4 quality tiers (`22/22`).

---

## Selective Upstream Sync

Both GitHub Actions ([`.github/workflows/upstream-sync.yml`](.github/workflows/upstream-sync.yml), daily at `03:30 UTC`) and the local CLI (`mlx-dspark-upgrade`, daily LaunchAgent at `04:15`) share [`.local-upgrade-policy.json`](.local-upgrade-policy.json) and [`scripts/selective_upstream_sync.py`](scripts/selective_upstream_sync.py). Each commit from `ARahim3/mlx-dspark` is evaluated in an isolated temporary Git worktree: safe runtime commits are imported automatically, while commits touching protected Turbo hot-path kernels or locally owned files are skipped cleanly for review.

```bash
mlx-dspark-upgrade --check                     # Dry-run triage of new upstream commits
mlx-dspark-upgrade --apply                     # Apply safe upstream commits + verify + restart
mlx-dspark-upgrade --inspect <SHA>             # Inspect any SKIP_HOTPATH / SKIP_CONFLICT commit
mlx-dspark-upgrade --apply --allow-commit SHA  # Explicitly opt in after reviewing
mlx-dspark-upgrade --status                    # Branch, MLX ABI, sync history, live /health
mlx-dspark-upgrade --rollback                  # Atomic rollback to latest backup/pre-upgrade-* tag
mlx-dspark-upgrade --rebuild-native            # Rebuild _inkling_turbo_moe after an MLX update
```

### Live Local Paths (After Installation)

| Role | Path / Endpoint |
| :--- | :--- |
| Isolated Python venv (editable install) | `~/.local/share/inkling-mlx/venv` |
| Native Menu Bar App | `~/.local/share/inkling-mlx/MLXMonitor.app` (`local.inkling-mlx.monitor`) |
| LaunchAgents | `~/Library/LaunchAgents/local.inkling-mlx{,.router,.monitor,.upgrade}.plist` |
| ANE bridge (built locally, gitignored) | `src/mlx_dspark/libane_mm.dylib` |
| Pool Router (OpenAI + Anthropic APIs) | `http://127.0.0.1:18128` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`) |
| Primary & Parallel Workers | `http://127.0.0.1:18129` (primary) · `http://127.0.0.1:18130+` (parallel) |
| Logs | `~/.local/share/inkling-mlx/{server,router,monitor,upgrade-launchd}.log` |

---

## Troubleshooting

<details>
<summary><strong><code>MLXMonitor.app</code> was skipped during install</strong></summary>

`MLXMonitor.app` targets the macOS 26 Liquid Glass SDK (`Swift 6.2+`). On macOS 15 or earlier, `install.sh` skips the UI cleanly while installing the full Turbo v3 server and native Metal kernels.

</details>

<details>
<summary><strong><code>launchctl bootstrap</code> error 5 when switching models</strong></summary>

Large GPU processes can take 1–2 seconds to release unified memory after `launchctl bootout`. Wait until `launchctl print "gui/$(id -u)/local.inkling-mlx"` exits non-zero before re-running `./scripts/install.sh` (see [Switching Models Cleanly](#switching-models-cleanly)).

</details>

<details>
<summary><strong><code>cmake not found</code> warning during install</strong></summary>

Install CMake via `brew install cmake` and run `mlx-dspark-upgrade --rebuild-native` (or re-run `./scripts/install.sh`) to compile `_inkling_turbo_moe`. Without CMake, the fused Python Metal fallback remains active automatically.

</details>

<details>
<summary><strong><code>+ Parallel</code> button is disabled in <code>MLXMonitor</code></strong></summary>

Spawning a parallel replica needs enough free unified memory for another copy of the loaded model (**`26 GB`** for Inkling-2-Mini) and **`Normal`** macOS memory pressure. Close memory-heavy apps or eject unused models to enable parallel spawning.

</details>

<details>
<summary><strong>The server log says <code>prefill ANE+GPU: off</code></strong></summary>

Either the probe measured less than `1.15×` on this chip (likely on Max/Ultra GPUs), the model has no compiled ANE shapes, or `libane_mm.dylib` is missing. Build it with `native/ane_prefill/build.py`, or set `MLX_DSPARK_ANE_PREFILL=force` to skip the probe.

</details>

<details>
<summary><strong>No remote hosts in the HUD's host menu</strong></summary>

The host menu lists only aliases that are in `~/.ssh/config`, are configured under `mlxMonitor.remoteHosts`, and answer `ssh -o BatchMode=yes` without a password prompt. Check `ssh -o BatchMode=yes <alias> true` from a terminal.

</details>

<details>
<summary><strong><code>mlx-dspark-upgrade</code> refuses to run</strong></summary>

The selective upgrader expects a clean Git working tree before evaluating upstream commits. Check `git status` and commit or stash any local modifications first.

</details>

---

## Uninstall

```bash
# Stop and remove the server, monitor and upgrader LaunchAgents, keeping the venv and logs
./scripts/uninstall.sh

# Stop and remove the pool router LaunchAgent as well
launchctl bootout "gui/$(id -u)/local.inkling-mlx.router" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"

# Full cleanup (also removes ~/.local/share/inkling-mlx including venv, logs, and MLXMonitor.app)
./scripts/uninstall.sh --purge
```

---

## Research, Papers & Credits

- **Research Archive, 3-Part Monograph & 3D Kernel Explorer:** [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments)
- **Fork Lineage & License:** Forked from [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark), which is built on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark) (MIT License; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
