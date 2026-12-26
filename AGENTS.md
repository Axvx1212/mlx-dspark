# mlx-dspark — Agent Instructions

This file gives coding agents (Claude Code, T3 Code, Codex, Cursor, etc.) the exact, portable procedures to install, run, switch models, verify, and safely maintain **`Axvx1212/mlx-dspark`** (a fork of `tranquilo12/mlx-dspark`) on any Apple Silicon MacBook.

---

## 1. Architecture & Script Map

| Role | Path / Service | Purpose |
| :--- | :--- | :--- |
| **Zero-prereq MacBook kickstart** | `scripts/quickstart.sh` | Checks Apple Silicon, RAM, Xcode CLT, `uv`, and `cmake`; offers a RAM-aware model picker; runs `install.sh --verify`. |
| **Unified installer** | `scripts/install.sh` | Defaults to `ornith-ai/Ornith-1.5-9B-MLX-4bit` in `dflash` mode (4-bit `Ornith-1.5-9B-DFlash`, BF16 KV, SSD prefix spill, ANE+GPU fused-MLP & hybrid-SDPA co-prefill); Inkling-2-Mini gets `dflash` + Turbo v3. Creates `$HOME/.local/share/inkling-mlx/venv`, builds native `_inkling_turbo_moe`, installs `local.inkling-mlx` (`:18129`), `local.inkling-mlx.router` (`:18128`), `MLXMonitor.app` (`local.inkling-mlx.monitor`), `mlx-dspark-doctor`, and optional daily upgrader. |
| **Live health & inference gate** | `scripts/doctor.py` (`mlx-dspark-doctor`) | Verifies hardware/MLX ABI, `:18129/health` Turbo v3 invariants, `:18128/health` router, `MLXMonitor.app`, and runs a live streaming smoke test reporting `tok/s` and TTFT. |
| **Native macOS Menu Bar UI** | `apps/MLXMonitor/` → `$HOME/.local/share/inkling-mlx/MLXMonitor.app` | SwiftUI + AppKit Liquid Glass HUD (macOS 26+) with live TPS trace, draft pips, GPU/RAM telemetry, one-click Verify, inline Model Switcher, `+ Parallel` spawning, and query snippet copy. |
| **UI-only build/restart** | `apps/MLXMonitor/build_app.sh` | Rebuilds, packages, ad-hoc signs, and restarts `MLXMonitor.app` without touching the inference worker. |
| **Pool router & T3/Pi sync** | `apps/MLXMonitor/router/install_router.sh` (`:18128`) | Auto-discovers `:18129–:18160` workers, routes OpenAI & Anthropic `/v1/*` APIs with prefix-cache stickiness, merges the `inkling-local` provider into `$HOME/.local/share/inkling-t3/agent/models.json` (other providers and hand-added keys are kept; the model list is the deployed models), and guards multi-replica fans. Opt-in `--sync-pi-agent` (also on `scripts/install.sh`, or `MLX_ROUTER_SYNC_PI_AGENT=1`) merges it into Pi's own `$HOME/.pi/agent/models.json` too; a reinstall without either flag keeps the current choice, and `--no-sync-pi-agent` turns it off. `--dry-run` prints the plist and changes nothing. |
| **Selective upstream sync** | `scripts/selective_upstream_sync.py` (`mlx-dspark-upgrade`) | Worktree-isolated daily sync from `ARahim3/mlx-dspark` governed by `.local-upgrade-policy.json`. |
| **Clean uninstall** | `scripts/uninstall.sh` | Stops and removes LaunchAgents; pass `--purge` to also delete `$HOME/.local/share/inkling-mlx`. |

> **Do not install or look for alternative UIs** (`apps/MacApp`, LM Studio, Ollama, Unsloth Studio) unless the user explicitly asks for them. This repository's native macOS HUD is `apps/MLXMonitor/`.

---

## 2. First-Time MacBook Setup

1. Check Unified Memory (`sysctl -n hw.memsize`):
   - **Default, any Mac from `16 GB`**: `ornith-ai/Ornith-1.5-9B-MLX-4bit` (`~5.8 GB` active, `~7.8 GB` peak) in `dflash` mode with the 4-bit `ornith-ai/Ornith-1.5-9B-DFlash` drafter, BF16 KV cache, ANE+GPU co-prefill (fused SwiGLU MLP, GDN/FA overlap, hybrid SDPA), and SSD-spilled prefix cache. `install.sh` picks all of that when the model is Ornith; see `docs/ANE_PREFILL.md` for the measurements.
   - **`>= 32 GB`, optional**: `thinkingmachines/Inkling-2-Mini` (base) or `OpenUncensored/Inkling-2-Mini-Uncensored` (abliterated). Both need `~21 GB` active RAM and run the Turbo v3 (`qvgo8` + `MegaMoE v3` + `DFlash 2` + `49k` empirical FR-Spec) stack in `dflash` mode.
   - Other options: `mlx-community/Qwen3-8B-8bit` (`~9 GB`) or `mlx-community/Qwen3-14B-8bit` (`~15 GB`, 24 GB+ Macs).
2. Run the unified quickstart or installer:
   ```bash
   # Interactive zero-prereq setup (installs uv/cmake if needed, picks model, verifies live)
   ./scripts/quickstart.sh

   # Non-interactive setup for a specific checkpoint (add --offline once cached)
   ./scripts/install.sh --verify                                    # Ornith-1.5-9B, dflash mode
   ./scripts/install.sh --model thinkingmachines/Inkling-2-Mini --verify   # 32 GB+: Turbo v3, dflash mode
   ```
3. Never point `mlx-dspark` at `.gguf` checkpoints — it loads native `safetensors`/MLX checkpoints only.

---

## 3. Switching Models Safely

- **Temporary / live hot-swap (keeps port `:18129` alive):** Use the Model Switcher drawer in `MLXMonitor.app` or `POST http://127.0.0.1:18129/admin/load` with `{"model": "<org/repo>", "mode": "dflash"}` for Ornith-1.5-9B, Inkling-2-Mini, and other models with a DFlash drafter (or `"mode": "lookup"` if you explicitly want drafter-free lookup mode).
- **Persistent LaunchAgent switch:** `scripts/install.sh` automatically runs `launchctl bootout` and waits for the GPU worker to exit cleanly before bootstrapping the updated plist (avoiding macOS `launchctl bootstrap` error 5):
  ```bash
  ./scripts/install.sh --model OpenUncensored/Inkling-2-Mini-Uncensored --verify
  ```

---

## 4. Verification Checklist (Required Before Reporting Ready)

Run `mlx-dspark-doctor` (or `python3 scripts/doctor.py`) and confirm all required checks pass:

```bash
python3 scripts/doctor.py
```

This validates:
1. Apple Silicon runtime, `mlx` version, and native `_inkling_turbo_moe` build.
2. `http://127.0.0.1:18129/health` reports `"status": "ok"`, expected `"model"`, the installed `"mode"` (`dflash` for Ornith-1.5-9B and Inkling-2-Mini), and (for Inkling-2-Mini) `"turbo": {"enabled": true, "precision": "qvgo8", "mega_moe_v3": true, "frspec_v": 49152}`.
3. `http://127.0.0.1:18128/health` reports `"status": "ok"`, `"ready_backends" >= 1`, and `/v1/models` lists the active model.
4. `MLXMonitor.app` is running (macOS 26+; skipped cleanly on older macOS).
5. One live streaming `POST http://127.0.0.1:18128/v1/chat/completions` returns valid tokens with measured `tok/s` and TTFT.

For T3 Code / T3-Voice integration, the router automatically updates `$HOME/.local/share/inkling-t3/agent/models.json` once `:18129/health` reports `"status": "ok"`.

---

## 5. Development & Upstream Sync Guardrails

- **Clean tree rule:** Keep the repository working tree clean when done — `local.inkling-mlx.upgrade` (`selective_upstream_sync.py`) refuses to run against dirty trees.
- **Protected hot-path files:** Never silently overwrite `protected_hotpath_files` or break `required_invariants` declared in `.local-upgrade-policy.json`. Any kernel or quantization change on Inkling-2-Mini must clear the 4-tier quality gate in `tranquilo12/TPSExperiments`.
- **Tests to run after modifying scripts, policy, router, or `MLXMonitor`:**
  ```bash
  PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
  "$PY" -m unittest tests/test_selective_sync.py tests/test_doctor.py -v
  PYTHONPATH="apps/MLXMonitor/router" "$PY" -m unittest \
    apps/MLXMonitor/router/test_fan_control.py apps/MLXMonitor/router/test_models_sync.py -v
  (cd apps/MLXMonitor && swift test && swift build -c release)
  ```
- **Tests to run after modifying the server, prefix cache, memory guard, ANE/CPU co-prefill or the generate loops.** Most of `tests/` (including `test_server.py`, `test_prefix_cache.py`, `test_memory_guard.py`) is pytest-style, and the live venv has no pytest. **Do not `pip install` anything into the live venv.** Run them through `uv`, which layers a throwaway pytest over the live venv's interpreter and packages (the venv itself is left unchanged). Set `PYTHONPATH` to the checkout's `src` so the code under test is imported, not the live editable install:
  ```bash
  PY="$HOME/.local/share/inkling-mlx/venv/bin/python"
  PYTHONPATH="$PWD/src" uv run --no-project --python "$PY" --with pytest --with hypothesis -- \
    python -m pytest -q -p no:cacheprovider tests/test_server.py tests/test_prefix_cache.py \
    tests/test_prefix_cache_stateful.py tests/test_memory_guard.py tests/test_engine_requests.py tests/test_ane_prefill.py \
    tests/test_anthropic.py tests/test_responses.py tests/test_generate_helpers.py
  # or the whole suite: ... python -m pytest -q -p no:cacheprovider tests
  ```
  `tests/test_prefix_cache_stateful.py` runs random request/shed/spill/restart histories against `PrefixCache` and is skipped without `hypothesis`. After changing `prefix_cache.py`, also run it once with `MLX_DSPARK_HYPOTHESIS_EXAMPLES=2000` (about a minute).

  Check the import path once with `... -- python -c "import mlx_dspark; print(mlx_dspark.__file__)"`. Server tests bind ephemeral ports (`127.0.0.1:0`) and never touch `:18128`/`:18129`. The real-bridge ANE tests load CoreML models when `src/mlx_dspark/libane_mm.dylib` (a gitignored build artefact) exists in the checkout, and skip otherwise. The whole suite has known failures on `main` (e.g. a stale `docs/data/cli.json` snapshot and some Inkling/DSpine numerics tests): run it on `main` too before blaming a change.
