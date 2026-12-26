#!/usr/bin/env bash
# Unified one-command installer for the mlx-dspark server + Pool Router + MLXMonitor Menu Bar UI.
# Default model: ornith-ai/Ornith-1.5-9B-MLX-4bit in dflash mode (4-bit Ornith-1.5-9B-DFlash, BF16 KV,
# ANE+GPU co-prefill with fused SwiGLU MLP and hybrid SDPA, SSD-spilled prefix cache).
# Inkling-2-Mini gets dflash + Turbo v3.
# Installs:
#   1. Isolated Python 3.13 venv (~/.local/share/inkling-mlx/venv) with editable mlx-dspark
#   2. Native CoreML ANE prefill bridge (libane_mm.dylib) and, with cmake, the C++/Metal MegaMoE
#      extension (_inkling_turbo_moe) Inkling-2-Mini's Turbo v3 uses
#   3. LaunchAgent `local.inkling-mlx` (OpenAI + Anthropic server on 127.0.0.1:18129)
#   4. LaunchAgent `local.inkling-mlx.router` (Pool router & T3/Pi sync on 127.0.0.1:18128)
#   5. MLXMonitor.app (Liquid Glass menu bar HUD) & `local.inkling-mlx.monitor`
#   6. CLI tools (`mlx-dspark-doctor`, `mlx-dspark-upgrade`) & optional daily 04:15 upstream sync
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIR="$HOME/.local/share/inkling-mlx"
VENV_DIR="$BASE_DIR/venv"
BIN_DIR="$BASE_DIR/bin"
LOCAL_BIN="$HOME/.local/bin"
LAUNCH_DIR="$HOME/Library/LaunchAgents"

MODEL="ornith-ai/Ornith-1.5-9B-MLX-4bit"
PORT="18129"
HOST="127.0.0.1"
CONTEXT_WINDOW="65536"
PRECISION="qvgo8"
# Empty = the model's profile decides (see "Per-model defaults" below).
MODE=""
KV_BITS=""
PREFIX_SLOTS=""
PREFIX_RUNGS=""
SPILL_DIR=""
SPILL_RAM_MB=""
PERSIST_DIR=""
NO_SPILL=0
NO_PERSIST=0
REASONING_EFFORT=""
THINKING_BUDGET=""
INSTALL_UI=1
INSTALL_ROUTER=1
INSTALL_AUTO_UPGRADE=1
VERIFY_AFTER=0
WAIT_TIMEOUT="900"
OFFLINE_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --context-window) CONTEXT_WINDOW="$2"; shift 2 ;;
    --reasoning-effort) REASONING_EFFORT="$2"; shift 2 ;;
    --thinking-budget) THINKING_BUDGET="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --kv-bits) KV_BITS="$2"; shift 2 ;;
    --prefix-cache-slots) PREFIX_SLOTS="$2"; shift 2 ;;
    --prefix-cache-rungs) PREFIX_RUNGS="$2"; shift 2 ;;
    --prefix-cache-dir) SPILL_DIR="$2"; shift 2 ;;
    --prefix-cache-max-ram-mb) SPILL_RAM_MB="$2"; shift 2 ;;
    --prefix-cache-persist-dir) PERSIST_DIR="$2"; shift 2 ;;
    --no-spill) NO_SPILL=1; shift ;;
    --no-persist) NO_PERSIST=1; shift ;;
    --no-ui) INSTALL_UI=0; shift ;;
    --no-router) INSTALL_ROUTER=0; shift ;;
    # opt-in sync of the router's inkling-local provider into ~/.pi/agent/models.json;
    # neither flag keeps whatever the installed router already does
    --sync-pi-agent) export MLX_ROUTER_SYNC_PI_AGENT=1; shift ;;
    --no-sync-pi-agent) export MLX_ROUTER_SYNC_PI_AGENT=0; shift ;;
    --no-auto-upgrade) INSTALL_AUTO_UPGRADE=0; shift ;;
    --verify|--wait) VERIFY_AFTER=1; shift ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    --offline) OFFLINE_FLAG="1"; shift ;;
    -h|--help)
      sed -n '2,13p' "$0"
      echo "Flags: --model REPO --mode auto|dspark|dflash|lookup|baseline --port PORT --host HOST --context-window N"
      echo "       --kv-bits 0|4|8 --prefix-cache-slots N --prefix-cache-rungs N --prefix-cache-dir DIR"
      echo "       --prefix-cache-max-ram-mb MB --prefix-cache-persist-dir DIR --no-spill --no-persist"
      echo "       --precision qvgo8|head8|bf16 (Inkling-2-Mini only)"
      echo "       --reasoning-effort low|medium|high --thinking-budget N (0 = no limit) --no-ui --no-router --sync-pi-agent|--no-sync-pi-agent"
      echo "       --no-auto-upgrade --verify [--wait-timeout SEC] --offline"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

# Per-model defaults. A flag given on the command line always wins.
MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
case "$MODEL_LC" in
  *ornith*) PROFILE="ornith" ;;
  *inkling-2-mini*) PROFILE="inkling" ;;
  *) PROFILE="generic" ;;
esac
case "$PROFILE" in
  ornith)
    # Measured on a 16 GB M4 MacBook Air (docs/ANE_PREFILL.md): 4-bit Ornith-1.5-9B-DFlash (+0.73 GB)
    # with BF16 KV (fast fused SDPA; 8-bit KV regresses verify 27-62%) and ANE+GPU fused MLP /
    # hybrid SDPA co-prefill; SSD spill keeps more 7.5k-token agent prefixes warm across turns.
    : "${MODE:=dflash}" "${KV_BITS:=0}" "${PREFIX_SLOTS:=6}" "${PREFIX_RUNGS:=8192}"
    : "${SPILL_DIR:=$HOME/.cache/mlx_dspark/prefix_spill}" "${SPILL_RAM_MB:=512}"
    : "${PERSIST_DIR:=$HOME/.cache/mlx_dspark/persistent_prefixes}"
    # One runaway <think> block took all 16,384 output tokens, 13 minutes, and never answered.
    : "${THINKING_BUDGET:=4096}"
    DEFAULT_SAMPLING=(--default-temperature 0.6 --default-top-p 0.95 --default-top-k 20)
    ;;
  inkling)
    : "${MODE:=dflash}" "${KV_BITS:=0}" "${PREFIX_RUNGS:=2048}" "${REASONING_EFFORT:=high}"
    DEFAULT_SAMPLING=()
    ;;
  *)
    : "${MODE:=dflash}" "${KV_BITS:=0}" "${PREFIX_RUNGS:=2048}" "${REASONING_EFFORT:=high}"
    DEFAULT_SAMPLING=()
    ;;
esac
if [[ "$NO_SPILL" -eq 1 ]]; then
  SPILL_DIR=""
  SPILL_RAM_MB=""
fi
if [[ "$NO_PERSIST" -eq 1 ]]; then
  PERSIST_DIR=""
fi

SERVE_ARGS=(serve --model "$MODEL" --mode "$MODE" --host "$HOST" --port "$PORT"
            --context-window "$CONTEXT_WINDOW")
[[ -n "$KV_BITS" && "$KV_BITS" != "0" ]] && SERVE_ARGS+=(--kv-bits "$KV_BITS")
[[ -n "$PREFIX_SLOTS" ]] && SERVE_ARGS+=(--prefix-cache-slots "$PREFIX_SLOTS")
if [[ -n "$SPILL_DIR" ]]; then
  SERVE_ARGS+=(--prefix-cache-dir "$SPILL_DIR")
  [[ -n "$SPILL_RAM_MB" ]] && SERVE_ARGS+=(--prefix-cache-max-ram-mb "$SPILL_RAM_MB")
fi
[[ -n "$PERSIST_DIR" ]] && SERVE_ARGS+=(--prefix-cache-persist-dir "$PERSIST_DIR")
SERVE_ARGS+=(--prefix-cache-rungs "$PREFIX_RUNGS" --max-batch 1)
[[ ${#DEFAULT_SAMPLING[@]} -gt 0 ]] && SERVE_ARGS+=("${DEFAULT_SAMPLING[@]}")
[[ -n "$REASONING_EFFORT" ]] && SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
[[ -n "$THINKING_BUDGET" && "$THINKING_BUDGET" != "0" ]] && SERVE_ARGS+=(--thinking-budget "$THINKING_BUDGET")

xml_escape() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
ARGS_XML="		<string>$(xml_escape "$VENV_DIR/bin/mlx-dspark")</string>"
for arg in "${SERVE_ARGS[@]}"; do
  ARGS_XML+=$'\n'"		<string>$(xml_escape "$arg")</string>"
done

# Turbo v3 knobs only mean something to Inkling-2-Mini.
TURBO_XML=""
if [[ "$PROFILE" == "inkling" ]]; then
  TURBO_XML="		<key>MLX_DSPARK_INKLING_TURBO</key>
		<string>1</string>
		<key>MLX_DSPARK_INKLING_TURBO_PRECISION</key>
		<string>$PRECISION</string>
		<key>MLX_DSPARK_SAMPLED_TREE</key>
		<string>1</string>"
fi

echo "==> Installing mlx-dspark ($MODEL, $MODE mode) + Router + MLXMonitor from $REPO_DIR"
mkdir -p "$BASE_DIR" "$BIN_DIR" "$LOCAL_BIN" "$LAUNCH_DIR"

# 1. Python venv + dependencies + editable install
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required (brew install uv, or run ./scripts/quickstart.sh to auto-install)." >&2
  exit 1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[1/6] Creating Python 3.13 virtualenv at $VENV_DIR..."
  uv venv --python 3.13 "$VENV_DIR"
else
  echo "[1/6] Reusing existing virtualenv at $VENV_DIR..."
fi

VENV_PY="$VENV_DIR/bin/python"
echo "[2/6] Installing editable mlx-dspark from $REPO_DIR..."
if "$VENV_PY" -c "import mlx, mlx_lm, mlx_vlm" >/dev/null 2>&1; then
  uv pip install --python "$VENV_PY" --no-deps -e "$REPO_DIR"
else
  uv pip install --python "$VENV_PY" -e "$REPO_DIR"
fi

# 2. Build native C++/Metal MegaMoE extension + CoreML ANE prefill bridge
echo "[3/6] Building native C++/Metal _inkling_turbo_moe extension..."
if ! command -v cmake >/dev/null 2>&1; then
  echo "WARNING: cmake not found (brew install cmake) — skipping native MegaMoE build (Python fused fallback active)." >&2
else
  "$VENV_PY" "$REPO_DIR/native/turbo_moe/build.py"
  "$VENV_PY" -c "import mlx.core as mx; print(mx.__version__)" > "$REPO_DIR/.mlx-version"
fi
if command -v clang++ >/dev/null 2>&1 && [[ -f "$REPO_DIR/native/ane_prefill/build.py" ]]; then
  "$VENV_PY" "$REPO_DIR/native/ane_prefill/build.py" || echo "WARNING: ANE prefill bridge build failed — GPU prefill fallback active." >&2
fi

# 3. Install LaunchAgent for local.inkling-mlx server (wait cleanly for GPU teardown)
echo "[4/6] Configuring LaunchAgent local.inkling-mlx (http://$HOST:$PORT · $MODEL)..."
SERVER_PLIST="$LAUNCH_DIR/local.inkling-mlx.plist"
OFFLINE_XML=""
if [[ -n "$SPILL_DIR" ]]; then
  mkdir -p "$SPILL_DIR"
  chmod 700 "$SPILL_DIR"
fi
if [[ -n "$PERSIST_DIR" ]]; then
  mkdir -p "$PERSIST_DIR"
  chmod 700 "$PERSIST_DIR"
fi
if [[ -n "$OFFLINE_FLAG" ]]; then
  OFFLINE_XML="		<key>HF_HUB_OFFLINE</key>
		<string>1</string>
		<key>TRANSFORMERS_OFFLINE</key>
		<string>1</string>"
fi

cat > "$SERVER_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>EnvironmentVariables</key>
	<dict>
$OFFLINE_XML
$TURBO_XML
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
	</dict>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>Label</key>
	<string>local.inkling-mlx</string>
	<key>ProgramArguments</key>
	<array>
$ARGS_XML
	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>StandardErrorPath</key>
	<string>$BASE_DIR/server.log</string>
	<key>StandardOutPath</key>
	<string>$BASE_DIR/server.log</string>
	<key>ThrottleInterval</key>
	<integer>30</integer>
	<key>WorkingDirectory</key>
	<string>$BASE_DIR</string>
</dict>
</plist>
EOF
cp -f "$SERVER_PLIST" "$BASE_DIR/local.inkling-mlx.plist"

UID_NUM="$(id -u)"
if launchctl print "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1; then
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1 || true
  # Wait for large Metal allocations to tear down (avoids macOS launchctl bootstrap error 5)
  for _ in $(seq 1 30); do
    launchctl print "gui/$UID_NUM/local.inkling-mlx" >/dev/null 2>&1 || break
    sleep 0.5
  done
fi
launchctl bootstrap "gui/$UID_NUM" "$SERVER_PLIST"
launchctl enable "gui/$UID_NUM/local.inkling-mlx"
launchctl kickstart -k "gui/$UID_NUM/local.inkling-mlx"

# 4. Install CLI wrappers (mlx-dspark-upgrade, mlx-dspark-doctor) + optional daily upgrader
cat > "$BIN_DIR/mlx-dspark-upgrade" <<EOF
#!/usr/bin/env bash
exec python3 "$REPO_DIR/scripts/selective_upstream_sync.py" --repo "$REPO_DIR" "\$@"
EOF
chmod +x "$BIN_DIR/mlx-dspark-upgrade"
ln -sf "$BIN_DIR/mlx-dspark-upgrade" "$LOCAL_BIN/mlx-dspark-upgrade"

cat > "$BIN_DIR/mlx-dspark-doctor" <<EOF
#!/usr/bin/env bash
exec python3 "$REPO_DIR/scripts/doctor.py" "\$@"
EOF
chmod +x "$BIN_DIR/mlx-dspark-doctor"
ln -sf "$BIN_DIR/mlx-dspark-doctor" "$LOCAL_BIN/mlx-dspark-doctor"

if [[ "$INSTALL_AUTO_UPGRADE" -eq 1 ]]; then
  UPGRADE_PLIST="$LAUNCH_DIR/local.inkling-mlx.upgrade.plist"
  cat > "$UPGRADE_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.inkling-mlx.upgrade</string>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:$LOCAL_BIN:/usr/bin:/bin:/usr/sbin:/sbin</string>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
	</dict>
	<key>ProgramArguments</key>
	<array>
		<string>$BIN_DIR/mlx-dspark-upgrade</string>
		<string>--apply</string>
	</array>
	<key>StartCalendarInterval</key>
	<dict>
		<key>Hour</key>
		<integer>4</integer>
		<key>Minute</key>
		<integer>15</integer>
	</dict>
	<key>RunAtLoad</key>
	<false/>
	<key>StandardOutPath</key>
	<string>$BASE_DIR/upgrade-launchd.log</string>
	<key>StandardErrorPath</key>
	<string>$BASE_DIR/upgrade-launchd.log</string>
	<key>WorkingDirectory</key>
	<string>$BASE_DIR</string>
</dict>
</plist>
EOF
  cp -f "$UPGRADE_PLIST" "$BASE_DIR/local.inkling-mlx.upgrade.plist"
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx.upgrade" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$UID_NUM" "$UPGRADE_PLIST"
  launchctl enable "gui/$UID_NUM/local.inkling-mlx.upgrade"
fi

# 5. Install & start local pool router (:18128)
if [[ "$INSTALL_ROUTER" -eq 1 ]]; then
  echo "[5/6] Installing & starting local pool router (http://127.0.0.1:18128)..."
  "$REPO_DIR/apps/MLXMonitor/router/install_router.sh"
else
  echo "[5/6] Skipping pool router (--no-router)."
fi

# 6. Build & install MLXMonitor menu bar UI
if [[ "$INSTALL_UI" -eq 1 ]]; then
  MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
  if command -v swift >/dev/null 2>&1 && [[ "$MACOS_MAJOR" -ge 26 ]]; then
    echo "[6/6] Building & installing MLXMonitor menu bar app..."
    "$REPO_DIR/apps/MLXMonitor/build_app.sh"
  else
    echo "[6/6] Skipping MLXMonitor UI (requires Swift 6.2+ & macOS 26 Liquid Glass SDK; detected macOS $(sw_vers -productVersion))."
  fi
else
  echo "[6/6] Skipping MLXMonitor UI (--no-ui)."
fi

if [[ "$VERIFY_AFTER" -eq 1 ]]; then
  echo ""
  echo "==> Waiting for model download & warmup, then running live validation..."
  python3 "$REPO_DIR/scripts/doctor.py" --worker-url "http://$HOST:$PORT" --wait "$WAIT_TIMEOUT"
else
  echo ""
  echo "==> Done! Server loading in background at http://$HOST:$PORT (router at http://127.0.0.1:18128)"
  echo "    Validate : mlx-dspark-doctor --wait 600"
  echo "    Health   : curl -s http://$HOST:$PORT/health | python3 -m json.tool"
  echo "    Upgrade  : mlx-dspark-upgrade --status"
fi
