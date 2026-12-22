#!/usr/bin/env bash
# Starts the speed screen in the background; safe to re-run (completed runs are skipped).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
if pgrep -f "$ROOT/screen.py" >/dev/null; then
  echo "Screen already running. Progress: tail -f $ROOT/screen.log"
  exit 0
fi
nohup python3 "$ROOT/screen.py" "$@" >>"$ROOT/screen.log" 2>&1 &
echo "Started (pid $!). Progress: tail -f $ROOT/screen.log"
echo "You can close this terminal; the screen keeps running."
