<div align="center">

# mlx-dspark · Ornith on a 16 GB Mac

**A local OpenAI- and Anthropic-compatible coding-agent server for Apple Silicon, tuned for Ornith-1.5-9B on a 16 GB MacBook Air: ANE+GPU co-prefill, an SSD-backed prefix cache, a memory guard that keeps agent sessions warm, and a Liquid Glass menu bar HUD.**

<p>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Cold_7.5k--token_TTFT-27.3_s_on_16_GB_M4_Air-0969da?style=flat-square&labelColor=1f2328" alt="27.3 s cold TTFT for a 7,493-token prompt on a 16 GB M4 MacBook Air"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Apple_Silicon-16_GB+-3d444d?style=flat-square&labelColor=1f2328" alt="Apple Silicon, 16 GB or more"></a>
  <a href="#mlxmonitor-ui"><img src="https://img.shields.io/badge/MLXMonitor-macOS_26%2B_SwiftUI-3d444d?style=flat-square&labelColor=1f2328" alt="MLXMonitor macOS 26+ SwiftUI"></a>
  <a href="#connect-a-client"><img src="https://img.shields.io/badge/APIs-OpenAI_%2B_Anthropic-3d444d?style=flat-square&labelColor=1f2328" alt="OpenAI and Anthropic APIs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3d444d?style=flat-square&labelColor=1f2328" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#how-it-fits-on-16-gb">How It Fits</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#connect-a-client">Clients</a> &nbsp;·&nbsp;
  <a href="#mlxmonitor-ui">MLXMonitor</a> &nbsp;·&nbsp;
  <a href="#troubleshooting">Troubleshooting</a>
</p>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ornith-prefill-ladder-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ornith-prefill-ladder-light.png">
  <img alt="Ornith-1.5-9B agent prefill on a 16 GB MacBook Air M4: cold time to first token for a 7,493-token prompt is 46.33 s in dspark mode with a 6.6 GB drafter, 39.35 s in GPU lookup mode, and 27.28 s in the default ANE+GPU lookup mode, with peak RAM of 13.48, 8.02 and 7.83 GB" src="docs/assets/ornith-prefill-ladder-light.png" width="920">
</picture>

</div>

---

## What This Is

A fork of [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark), which is built on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark). The upstream projects aim for maximum tokens per second on large Macs. This fork runs a coding agent (Pi in T3 Code, Claude Code) on a fanless **16 GB MacBook Air M4**, where the limit is memory, not speed.

The default model is [`ornith-ai/Ornith-1.5-9B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-9B-MLX-4bit). An agent sends about 7,500 tokens of system prompt and tool definitions on every turn, so what matters most is how fast that prompt is processed the first time, and that it stays cached afterwards.

| Component | What It Does | Source |
| :--- | :--- | :--- |
| **ANE+GPU Co-Prefill** | A zero-copy CoreML bridge runs part of each wide prefill matmul on the Neural Engine while the GPU computes the rest. A one-time probe turns it on only where it is at least `1.15×` faster. Cold 7,493-token TTFT on the 16 GB Air: `39.35 s → 27.28 s` | [`src/mlx_dspark/ane_prefill.py`](src/mlx_dspark/ane_prefill.py) · [`native/ane_prefill/`](native/ane_prefill/) · [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md) |
| **Prefix Cache with SSD Spill** | Keeps up to 6 conversations cached, with checkpoints every 8,192 tokens. Past 512 MB of RAM it spills them to disk and reloads them instead of prefilling again. Each server keeps a private spill directory, and a failed write or reload falls back to RAM or a cache miss without failing the request | [`src/mlx_dspark/prefix_cache.py`](src/mlx_dspark/prefix_cache.py) |
| **Memory Guard** | Sheds cached state under memory pressure instead of letting macOS swap the model. A WARN shed waits until the prefill finishes and keeps the checkpoint the next turn resumes from. A CRITICAL shed also suspends ANE prefill for the session | [`src/mlx_dspark/memory_guard.py`](src/mlx_dspark/memory_guard.py) |
| **Pool Router** | One endpoint (`:18128`) for OpenAI and Anthropic clients, with prefix-cache-sticky routing across workers. It keeps T3 Code's (and optionally Pi's) `models.json` in sync with the loaded model | [`apps/MLXMonitor/router/`](apps/MLXMonitor/router/) |
| **MLXMonitor HUD** | A native SwiftUI + AppKit menu bar app: live tok/s, prefill progress, GPU and RAM telemetry, a model switcher, Claude/agy usage limits, a T3 Code sessions strip, and stats for remote hosts over SSH | [`apps/MLXMonitor/`](apps/MLXMonitor/) |
| **Installer, Doctor & Upstream Sync** | One-command setup, a live end-to-end check (`mlx-dspark-doctor`), and a daily sync that takes safe upstream commits and skips ones that touch protected files | [`scripts/`](scripts/) |

---

## Quick Start

### Prerequisites

| Requirement | Minimum | Notes |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon, `16 GB` unified memory | Ornith needs `~5.5 GB` active and peaked under `8 GB` across two agent turns |
| **macOS** | macOS 15+ for the server and router | `MLXMonitor.app` needs macOS 26+; the installer skips it cleanly on older versions |
| **CLI Tools** | `git`, [`uv`](https://docs.astral.sh/uv/), Xcode Command Line Tools | `clang++` from the Command Line Tools builds the ANE bridge |

### One Command

On a fresh Mac, this checks the hardware, installs `uv` if needed, asks which model to start with (Ornith by default), installs everything, and runs a live check:

```bash
curl -fsSL https://raw.githubusercontent.com/Axvx1212/mlx-dspark/main/scripts/quickstart.sh | bash
```

Add `-s -- --yes` after `bash` to skip the questions and take the defaults.

> **Using a coding agent?** Clone the repo and ask it to set things up. [`AGENTS.md`](AGENTS.md) has the install, model-switching and verification steps.

### Manual Install

```bash
git clone https://github.com/Axvx1212/mlx-dspark.git ~/.local/share/inkling-mlx/src/mlx-dspark
cd ~/.local/share/inkling-mlx/src/mlx-dspark
./scripts/install.sh --verify
```

This installs:

- a Python 3.13 venv at `~/.local/share/inkling-mlx/venv`, with mlx-dspark as an editable install
- the ANE bridge `libane_mm.dylib`, compiled for this Mac
- the server (`:18129`), router (`:18128`) and `MLXMonitor.app` LaunchAgents
- the `mlx-dspark-doctor` and `mlx-dspark-upgrade` commands
- a daily 04:15 upstream-sync job

The `inkling-mlx` paths and LaunchAgent names date from earlier versions of this project. They are kept so existing installs keep working.

<details>
<summary><strong>All <code>install.sh</code> flags</strong></summary>

Each model has its own defaults. Ornith gets the 16 GB setup below; other models get `dflash` mode, `2048`-token checkpoints, `high` reasoning effort and no spill. A flag you pass always wins.

| Flag | Ornith Default | Purpose |
| :--- | :--- | :--- |
| `--model <REPO>` | `ornith-ai/Ornith-1.5-9B-MLX-4bit` | Hugging Face repo or local MLX checkpoint (`safetensors`/MLX only, not GGUF) |
| `--mode <MODE>` | `dflash` | `auto`, `dspark`, `dflash`, `lookup` or `baseline` |
| `--context-window <N>` | `65536` | Maximum context in tokens |
| `--kv-bits <0\|4\|8>` | `0` | Quantize the KV cache (`0` = BF16 fast fused SDPA) |
| `--prefix-cache-slots <N>` | `6` | Conversations kept in the prefix cache |
| `--prefix-cache-rungs <N>` | `8192` | Checkpoint the cache every N prompt tokens |
| `--prefix-cache-dir <DIR>` | `~/.cache/mlx_dspark/prefix_spill` | Directory for the SSD spill tier |
| `--prefix-cache-max-ram-mb <MB>` | `512` | Spill once the cache holds more RAM than this |
| `--no-spill` | off | Keep the prefix cache in RAM only |
| `--reasoning-effort <LVL>` | unset | `low`, `medium` or `high` |
| `--verify` / `--wait` | off | Wait for download and warmup, then run `mlx-dspark-doctor` |
| `--wait-timeout <SEC>` | `900` | How long `--verify` waits |
| `--port <PORT>` / `--host <HOST>` | `18129` / `127.0.0.1` | Server address |
| `--offline` | off | Set `HF_HUB_OFFLINE=1` once the weights are cached |
| `--sync-pi-agent` / `--no-sync-pi-agent` | unchanged | Also merge the `inkling-local` provider into `~/.pi/agent/models.json`, or stop. With neither flag, a reinstall keeps the current choice |
| `--no-router` / `--no-ui` / `--no-auto-upgrade` | off | Skip the router, `MLXMonitor.app` or the daily upgrade job |
| `--precision <MODE>` | `qvgo8` | Inkling-2-Mini only: Turbo v3 precision |

Ornith also gets default sampling of temperature `0.6`, top-p `0.95` and top-k `20` for requests that don't set their own.

</details>

### Verify

```bash
mlx-dspark-doctor               # 15-second end-to-end check with a live streamed prompt
mlx-dspark-doctor --wait 600    # wait for a download or warmup first
mlx-dspark-doctor --json        # machine-readable report
```

The doctor checks the hardware and MLX build, the server's `/health`, the router, `MLXMonitor.app`, and one streamed request, reporting tok/s and TTFT.

### Architecture

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-ornith-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-ornith-light.png">
  <img alt="Local runtime on a 16 GB MacBook Air M4: clients connect to the pool router on :18128, which routes to the mlx-dspark worker on :18129 running Ornith-1.5-9B in lookup mode with ANE+GPU co-prefill and a RAM-to-SSD prefix cache; MLXMonitor.app and the selective upgrader run alongside" src="docs/assets/architecture-ornith-light.png" width="920">
</picture>
</p>

---

## How It Fits on 16 GB

The first version of this setup ran Ornith in `dspark` mode with a 6.6 GB drafter model. On 16 GB that pushed the memory guard into evicting the 7,500-token agent prefix between turns, so a turn could cost a 60-second cold prefill. The current defaults trade some decode speed for keeping that prefix cached:

1. **`lookup` drafting instead of a drafter model.** Drafts come from n-grams already in the context, so there's no second model in memory. This cut startup peak RAM from `13.48 GB` to `5.14 GB`. Decode drops to about `21–24 tok/s`, but repeated code still drafts up to 9 tokens a round.
2. **ANE+GPU co-prefill** speeds up the cold first turn by `1.44×` over GPU-only prefill.
3. **An 8-bit KV cache and the SSD spill** stretch how many agent sessions stay warm in the RAM that's left.

The trade-offs are written up in [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md):

- Prefill on the ANE runs in FP16, so it is close to but not bit-identical with GPU BF16 (KL `0.000131`, same top-5 tokens).
- Only the shapes of models with hidden size `4096` and intermediate size `12288` are compiled for the ANE. Other models use GPU prefill.
- The doc also lists the experiments that were tried and dropped.

---

## Benchmarks

Measured on a fanless **MacBook Air M4** (10-core CPU, 8-core GPU, 16 GB) with `ornith-ai/Ornith-1.5-9B-MLX-4bit`. Each turn sends a 7,000–7,500-token agent system prompt, as Pi does in T3 Code. These runs used a 32k context without KV quantization or SSD spill. Full numbers are in [`docs/ANE_PREFILL.md`](docs/ANE_PREFILL.md).

| Metric | `dspark` mode (6.6 GB drafter) | GPU `lookup` mode | **ANE+GPU `lookup` mode** |
| :--- | ---: | ---: | ---: |
| Cold TTFT, 7,493 tokens | `46.33 s` | `39.35 s` | **`27.28 s`** |
| Startup peak RAM | `13.48 GB` | `5.14 GB` | **`5.14 GB`** |
| Peak RAM across two turns | `13.48 GB` | `8.02 GB` | **`7.83 GB`** |
| Memory pressure / cache sheds | warn, 2 sheds | normal, 0 | **normal, 0** |
| Warm TTFT on a prefix hit | `0.99 s` | `0.88 s` | `1.09 s` |
| Decode | `28–44 tok/s` | `21–25 tok/s` | `21–24 tok/s` |
| Thermal state | not recorded | not recorded | nominal throughout |

---

## Connect a Client

Point clients at the **router, `http://127.0.0.1:18128`**. Run `curl -s http://127.0.0.1:18128/v1/models` to see the model ID.

#### Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18128 claude
```

#### T3 Code and Pi

When the server is ready, the router merges an `inkling-local` provider into `~/.local/share/inkling-t3/agent/models.json`, so `inkling-local/<model-id>` shows up in T3 Code and T3-Voice. Other providers and hand-added keys in the file are kept, and the file is only rewritten when something changes. Models are listed as `anthropic-messages`, so T3 Code can defer optional MCP tools.

To add the provider to Pi's own `~/.pi/agent/models.json` too, install with `--sync-pi-agent`. Running `./apps/MLXMonitor/router/install_router.sh --dry-run` prints the router's plist without changing anything.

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

## Switching Models

- **Live, keeping `:18129` up:** use the model switcher in `MLXMonitor.app`, or:

  ```bash
  curl -s http://127.0.0.1:18129/admin/load -H "Content-Type: application/json" \
    -d '{"model": "ornith-ai/Ornith-1.5-9B-MLX-4bit", "mode": "lookup"}'
  ```

- **Persistent:** re-run the installer with another model. It waits for the old GPU process to exit before starting the new one:

  ```bash
  ./scripts/install.sh --model mlx-community/Qwen3-8B-8bit --verify
  ```

| Model | Repo | Active RAM | Mode | Notes |
| :--- | :--- | ---: | :--- | :--- |
| **Ornith-1.5-9B (4-bit)** | `ornith-ai/Ornith-1.5-9B-MLX-4bit` | `~5.5 GB` | `lookup` | Default, with ANE+GPU co-prefill |
| Qwen3-8B (8-bit) | `mlx-community/Qwen3-8B-8bit` | `~9 GB` | `dflash` | |
| Qwen3-14B (8-bit) | `mlx-community/Qwen3-14B-8bit` | `~15 GB` | `dflash` | 24 GB+ Macs |
| Inkling-2-Mini | `thinkingmachines/Inkling-2-Mini` | `~21 GB` | `dflash` | 32 GB+ Macs; see [Inkling-2-Mini](#inkling-2-mini-on-32-gb-macs) |

Other MLX checkpoints work too. Drafters are resolved in [`src/mlx_dspark/load.py`](src/mlx_dspark/load.py).

---

## Tuning

### Prefix Cache SSD Spill

The spill tier is on by default for Ornith (`--prefix-cache-dir`, `--prefix-cache-max-ram-mb 512`).

- Each server writes only in its own `pc-<pid>-<random>` subdirectory (mode `0700`) and removes it on exit. Directories left by crashed servers are cleaned up at the next start.
- A full disk or a missing directory never fails a request: the conversation stays in RAM and spilling pauses for a minute.
- `/metrics` counts every spill, reload and failure under `prefix_cache.spill`.

### ANE+GPU Co-Prefill

The server uses the ANE when `src/mlx_dspark/libane_mm.dylib` exists. `install.sh` builds it. To rebuild it yourself:

```bash
"$HOME/.local/share/inkling-mlx/venv/bin/python" native/ane_prefill/build.py
```

On the first load of each model, a probe times the widest layer and caches the result. ANE prefill turns on at `≥ 1.15×`. Set `MLX_DSPARK_ANE_PREFILL=force` in the server plist to skip the probe. Larger GPUs (Max, Ultra) are expected to stay on GPU prefill.

---

## MLXMonitor UI

`MLXMonitor.app` (`~/.local/share/inkling-mlx/MLXMonitor.app`) shows a text readout in the menu bar and opens a Liquid Glass popover when clicked or pinned.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlxmonitor-showcase-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/mlxmonitor-showcase-light.png">
  <img alt="MLXMonitor menu bar HUD: the detailed view with a live tok/s trace, draft acceptance pips, engine details, GPU trace and unified memory, and a two-replica parallel pool with the one-click query snippet drawer" src="docs/assets/mlxmonitor-showcase-light.png" width="920">
</picture>
</p>

<p align="center">
  <img src="docs/assets/mlxmonitor-live.gif" alt="Animated walkthrough of MLXMonitor.app: idle, prompt prefill progress, live decoding with draft pips and GPU trace, and the snippet drawer" width="440">
</p>
<p align="center"><sub><i>Screenshots from an M3 Max running Inkling-2-Mini. The HUD is the same with Ornith on a 16 GB Air; the Fans row is hidden there.</i></sub></p>

| Surface | What You See / Do |
| :--- | :--- |
| **Menu Bar Readout** | Resident memory when ready (`● MLX 6G`), live tok/s while decoding, `● pf 78%` while prefilling, the pool total with parallel replicas, load progress, and `○ MLX` when stopped |
| **Live Telemetry** | Scrubbable tok/s curve, draft acceptance per round, GPU utilization or power, and unified memory |
| **Verify** | The shield button runs a real streamed prompt and shows tok/s and TTFT |
| **Model Switcher** | Hot-swap between presets and cached checkpoints, with RAM-fit hints, or load any `org/repo`. Ornith is the default preset, and Inkling-2-Mini is hidden on Macs under 32 GB |
| **Query Snippets** | Copy ready-to-run `curl`, Python, URL or Claude Code snippets |
| **`+ Parallel`** | Start another replica on `:18130+` when there is RAM for the loaded model and memory pressure is normal |
| **Controls** | Compact/Detailed density, Pin as a floating window, Eject (free the weights), Restart, open the log, Quit. The Fans row is hidden on fanless MacBook Airs |

### Usage, Sessions & Remote Hosts

The host bar at the top of the popover switches between **This Mac** and any reachable `~/.ssh/config` alias. These views poll only while the popover is open.

| View | What It Shows |
| :--- | :--- |
| **Usage** | Claude Code limits from `claude -p /usage` (a local command that spends no tokens) and agy limits from `agy usage --json`, as `% left` with pace and reset countdown, refreshed every 5 minutes. Low (`≤ 30%`) and near-limit (`≤ 10%`) limits are labelled, not just coloured |
| **Sessions Strip** | T3 Code's in-flight runs and threads waiting on subagents, read from its `statev2.sqlite` in read-only mode every 3 s |
| **Remote Host Cards** | CPU %, load and iGPU traces, plus a Jellyfin card with its streaming rate when the host runs Jellyfin. Hosts are probed over `ssh -o BatchMode=yes` every 2–120 s (default 5 s, set on the host's system card) |

Choose which SSH aliases appear:

```bash
defaults write local.inkling-mlx.monitor mlxMonitor.remoteHosts -array myserver another-host
```

Rebuild and restart the app without touching the server: `./apps/MLXMonitor/build_app.sh`.

---

## Inkling-2-Mini on 32 GB+ Macs

The Turbo v3 stack from `tranquilo12/mlx-dspark` still ships here. It includes native C++/Metal MegaMoE v3 kernels, `qvgo8` mixed precision, a GPU sampled tree and the DFlash 2 drafter, measured at `113 tok/s` on an M3 Max. It needs about 21 GB of active RAM, so it is no longer the default:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/throughput-ladder-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/throughput-ladder-light.png">
  <img alt="Inkling-2-Mini throughput ladder on an Apple M3 Max: 29.82 tok/s with GGUF and 30.20 tok/s with stock MLX, up to 113.05 tok/s greedy and 105.60 tok/s sampled with Turbo v3" src="docs/assets/throughput-ladder-light.png" width="920">
</picture>

```bash
brew install cmake    # builds the native MegaMoE kernels
./scripts/install.sh --model thinkingmachines/Inkling-2-Mini --verify
```

This installs `dflash` mode with the Turbo v3 settings. The kernels, benchmarks and quality gates are in [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).

---

## Upstream Sync

`mlx-dspark-upgrade` (daily at 04:15) and the GitHub Action [`.github/workflows/upstream-sync.yml`](.github/workflows/upstream-sync.yml) both use [`.local-upgrade-policy.json`](.local-upgrade-policy.json). Each commit from `ARahim3/mlx-dspark` is tested in a temporary worktree. Safe commits are applied, and commits that touch protected or locally owned files are skipped for review.

```bash
mlx-dspark-upgrade --check                     # dry run
mlx-dspark-upgrade --apply                     # apply safe commits, verify, restart
mlx-dspark-upgrade --inspect <SHA>             # look at a skipped commit
mlx-dspark-upgrade --apply --allow-commit SHA  # take a skipped commit after review
mlx-dspark-upgrade --status                    # branch, MLX version, history, /health
mlx-dspark-upgrade --rollback                  # back to the latest pre-upgrade tag
mlx-dspark-upgrade --rebuild-native            # rebuild native code after an MLX update
```

### Paths

| Role | Path / Endpoint |
| :--- | :--- |
| Python venv (editable install) | `~/.local/share/inkling-mlx/venv` |
| Menu bar app | `~/.local/share/inkling-mlx/MLXMonitor.app` |
| LaunchAgents | `~/Library/LaunchAgents/local.inkling-mlx{,.router,.monitor,.upgrade}.plist` |
| Router | `http://127.0.0.1:18128` (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/responses`) |
| Server / parallel replicas | `http://127.0.0.1:18129` · `:18130+` |
| Prefix cache spill | `~/.cache/mlx_dspark/prefix_spill` |
| ANE bridge (built locally, gitignored) | `src/mlx_dspark/libane_mm.dylib` |
| Logs | `~/.local/share/inkling-mlx/{server,router,monitor,upgrade-launchd}.log` |

---

## Troubleshooting

<details>
<summary><strong>The server log says <code>prefill ANE+GPU: off</code></strong></summary>

Either the probe measured less than `1.15×` on this chip, the model has no compiled ANE shapes, or `libane_mm.dylib` is missing. Rebuild it with `native/ane_prefill/build.py`, or set `MLX_DSPARK_ANE_PREFILL=force` to skip the probe.

</details>

<details>
<summary><strong>Every agent turn re-prefills the whole prompt</strong></summary>

Check `/health` for `memory_guard` sheds and the server log for spill failures. Close memory-heavy apps, keep the SSD spill on, and avoid loading a drafter model next to Ornith on 16 GB.

</details>

<details>
<summary><strong><code>launchctl bootstrap</code> error 5 when switching models</strong></summary>

A large GPU process can take a few seconds to release memory after `launchctl bootout`. `install.sh` waits for it. If you switch by hand, wait until `launchctl print "gui/$(id -u)/local.inkling-mlx"` fails before bootstrapping again.

</details>

<details>
<summary><strong><code>MLXMonitor.app</code> was skipped during install</strong></summary>

It needs macOS 26 and Swift 6.2+. On older macOS the installer still sets up the server and router.

</details>

<details>
<summary><strong>No remote hosts in the HUD's host menu</strong></summary>

The menu lists only aliases that are in `~/.ssh/config`, are configured under `mlxMonitor.remoteHosts`, and answer `ssh -o BatchMode=yes` without a password prompt. Test with `ssh -o BatchMode=yes <alias> true`.

</details>

<details>
<summary><strong><code>mlx-dspark-upgrade</code> refuses to run</strong></summary>

It needs a clean working tree. Commit or stash local changes first.

</details>

---

## Uninstall

```bash
# Stop and remove the server, monitor and upgrade LaunchAgents, keeping the venv and logs
./scripts/uninstall.sh

# Remove the router too
launchctl bootout "gui/$(id -u)/local.inkling-mlx.router" 2>/dev/null || true
rm -f "$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"

# Remove everything under ~/.local/share/inkling-mlx, including the venv, logs and MLXMonitor.app
./scripts/uninstall.sh --purge
```

---

## Credits

- Forked from [`tranquilo12/mlx-dspark`](https://github.com/tranquilo12/mlx-dspark) (Turbo v3, MLXMonitor, router), which is built on [`ARahim3/mlx-dspark`](https://github.com/ARahim3/mlx-dspark). MIT License; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Turbo v3 research: [`tranquilo12/TPSExperiments`](https://github.com/tranquilo12/TPSExperiments).
