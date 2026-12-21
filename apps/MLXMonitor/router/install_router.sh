#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_BIN="$HOME/.local/share/inkling-mlx/bin/mlx-router.py"
VENV_PYTHON="$HOME/.local/share/inkling-mlx/venv/bin/python"
PLIST_PATH="$HOME/Library/LaunchAgents/local.inkling-mlx.router.plist"
LOG_PATH="$HOME/.local/share/inkling-mlx/router.log"
PI_AGENT_MODELS="$HOME/.pi/agent/models.json"

usage() {
  cat <<USAGE
Usage: install_router.sh [--sync-pi-agent | --no-sync-pi-agent] [--dry-run]

  --sync-pi-agent     Opt-in. Also merge the router's inkling-local provider into Pi's own
                      $PI_AGENT_MODELS (T3 Code's Pi reads that file; by default the router
                      only writes ~/.local/share/inkling-t3/agent/models.json). The merge keeps
                      every other provider and key. Same as MLX_ROUTER_SYNC_PI_AGENT=1.
  --no-sync-pi-agent  Turn it off again (MLX_ROUTER_SYNC_PI_AGENT=0).
                      With neither, a reinstall keeps what the installed router already does.
  --dry-run           Print the LaunchAgent plist and exit; installs, copies and starts nothing.
USAGE
}

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"; s="${s//</&lt;}"; s="${s//>/&gt;}"
  printf '%s' "$s"
}

# "" = not asked either way: keep the installed router's setting (so re-running
# ./scripts/install.sh, e.g. for a persistent model switch, never silently turns it off)
case "$(printf '%s' "${MLX_ROUTER_SYNC_PI_AGENT:-}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) SYNC_PI_AGENT=1 ;;
  0|false|no|off) SYNC_PI_AGENT=0 ;;
  "") SYNC_PI_AGENT="" ;;
  *) echo "ERROR: MLX_ROUTER_SYNC_PI_AGENT must be 1 or 0" >&2; exit 2 ;;
esac
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --sync-pi-agent) SYNC_PI_AGENT=1 ;;
    --no-sync-pi-agent) SYNC_PI_AGENT=0 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

EXTRA_MODELS=""
if [[ "$SYNC_PI_AGENT" == "1" ]]; then
  EXTRA_MODELS="$PI_AGENT_MODELS"
elif [[ -z "$SYNC_PI_AGENT" && -f "$PLIST_PATH" ]]; then
  EXTRA_MODELS="$(/usr/bin/plutil -extract EnvironmentVariables.MLX_ROUTER_EXTRA_MODELS_JSON \
    raw -o - "$PLIST_PATH" 2>/dev/null || true)"
fi
EXTRA_ENV=""
if [[ -n "$EXTRA_MODELS" ]]; then
  EXTRA_ENV="
		<key>MLX_ROUTER_EXTRA_MODELS_JSON</key>
		<string>$(xml_escape "$EXTRA_MODELS")</string>"
fi

write_plist() {
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>local.inkling-mlx.router</string>
	<key>ProgramArguments</key>
	<array>
		<string>$VENV_PYTHON</string>
		<string>$INSTALL_BIN</string>
	</array>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PYTHONUNBUFFERED</key>
		<string>1</string>
		<key>MLX_ROUTER_HOST</key>
		<string>127.0.0.1</string>
		<key>MLX_ROUTER_PORT</key>
		<string>18128</string>$EXTRA_ENV
	</dict>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<true/>
	<key>StandardOutPath</key>
	<string>$LOG_PATH</string>
	<key>StandardErrorPath</key>
	<string>$LOG_PATH</string>
	<key>ThrottleInterval</key>
	<integer>5</integer>
</dict>
</plist>
EOF
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  write_plist
  exit 0
fi

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Python venv not found at $VENV_PYTHON" >&2
  exit 1
fi

mkdir -p "$(dirname "$INSTALL_BIN")"
cp "$SCRIPT_DIR/mlx_router.py" "$INSTALL_BIN"
cp "$SCRIPT_DIR/fan_control.py" "$(dirname "$INSTALL_BIN")/fan_control.py"
chmod +x "$INSTALL_BIN"
write_plist > "$PLIST_PATH"
if [[ -n "$EXTRA_MODELS" ]]; then
  echo "[info] router will also merge inkling-local into $EXTRA_MODELS"
fi

UID_NUM="$(id -u)"
if launchctl print "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1; then
  launchctl bootout "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1 || true
  for _ in 1 2 3 4 5 6; do
    launchctl print "gui/$UID_NUM/local.inkling-mlx.router" >/dev/null 2>&1 || break
    sleep 0.3
  done
fi

# Ensure port 18128 is released (clears any orphaned mlx-router.py left outside launchd)
for _ in $(seq 1 12); do
  if ! lsof -tiTCP:18128 -sTCP:LISTEN >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done
ORPHANS="$(lsof -tiTCP:18128 -sTCP:LISTEN 2>/dev/null || true)"
if [[ -n "$ORPHANS" ]]; then
  for pid in $ORPHANS; do
    owner="$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    cmd="$(ps -o command= -p "$pid" 2>/dev/null || true)"
    if [[ "$owner" == "$UID_NUM" && "$cmd" == *"mlx-router.py"* ]]; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 8); do
    if ! lsof -tiTCP:18128 -sTCP:LISTEN >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
  ORPHANS="$(lsof -tiTCP:18128 -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "$ORPHANS" ]]; then
    for pid in $ORPHANS; do
      owner="$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
      cmd="$(ps -o command= -p "$pid" 2>/dev/null || true)"
      if [[ "$owner" == "$UID_NUM" && "$cmd" == *"mlx-router.py"* ]]; then
        kill -KILL "$pid" 2>/dev/null || true
      fi
    done
    sleep 0.25
  fi
fi

launchctl bootstrap "gui/$UID_NUM" "$PLIST_PATH"
sleep 0.5
if ! launchctl print "gui/$UID_NUM/local.inkling-mlx.router" 2>/dev/null | grep -q "pid = "; then
  launchctl kickstart "gui/$UID_NUM/local.inkling-mlx.router"
fi

for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
  if curl -fsS http://127.0.0.1:18128/health >/dev/null 2>&1 \
     && launchctl print "gui/$UID_NUM/local.inkling-mlx.router" 2>/dev/null | grep -q "pid = "; then
    echo "[done] local.inkling-mlx.router listening on http://127.0.0.1:18128"
    exit 0
  fi
  sleep 0.25
done

echo "ERROR: router did not respond cleanly under launchd on :18128; check $LOG_PATH" >&2
launchctl print "gui/$UID_NUM/local.inkling-mlx.router" 2>&1 | head -n 30 || true
tail -n 30 "$LOG_PATH" 2>/dev/null || true
exit 1
