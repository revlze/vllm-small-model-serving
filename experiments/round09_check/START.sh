#!/usr/bin/env bash
# Starts the Round 09 pre-check in the background; safe to re-run (finished stages are skipped).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
if pgrep -f "$ROOT/check.py" >/dev/null; then
  echo "Already running. Progress: tail -f $ROOT/check.log"
  exit 0
fi
nohup python3 "$ROOT/check.py" "$@" >>"$ROOT/check.log" 2>&1 &
echo "Started (pid $!). Progress: tail -f $ROOT/check.log"
echo "You can close this terminal; the run keeps going."
