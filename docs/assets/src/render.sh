#!/usr/bin/env bash
# Render the README images from these HTML sources with headless Chrome (2x, light and dark).
#   docs/assets/src/render.sh
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(dirname "$SRC")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

render() {  # name height [width]
  local name="$1" height="$2" width="${3:-960}" theme
  for theme in light dark; do
    "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
      --user-data-dir="$TMP/profile-$name-$theme" --window-size="$width,$height" \
      --screenshot="$OUT/$name-$theme.png" "file://$SRC/$name.html#$theme" >/dev/null 2>&1
    echo "wrote $OUT/$name-$theme.png"
  done
}

render ornith-prefill-ladder 430
render ornith-benchmark-gains 670
render architecture-ornith 490
render mlxmonitor-showcase 712 1240
