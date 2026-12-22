#!/usr/bin/env bash
# Starts the Round07 fit pipeline in the background; safe to re-run (finished stages are skipped).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
# v5 default: Granite-4.0-350M first, Qwen2.5-0.5B if Granite misses a gate
if [ "$#" -eq 0 ]; then set -- --only granite-350m,qwen25-05b; fi
if pgrep -f "$ROOT/fit.py" >/dev/null; then
  echo "Already running. Progress: tail -f $ROOT/fit.log"
  if pgrep -f "$ROOT/tools/tg_notify.py" >/dev/null; then
    echo "Telegram notifications are on."
  else
    echo "Telegram notifications are off."
  fi
  exit 0
fi
telegram_offset=""
if [ -n "${TG_BOT_TOKEN:+set}" ] && [ -n "${TG_CHAT_ID:+set}" ]; then
  telegram_offset=0
  # Include lines from this run even if fit.py writes before the notifier starts.
  if [ -f "$ROOT/fit.log" ]; then
    telegram_offset=$(wc -c <"$ROOT/fit.log") || telegram_offset=0
  fi
fi
nohup python3 "$ROOT/fit.py" "$@" >>"$ROOT/fit.log" 2>&1 &
echo "Started (pid $!). Progress: tail -f $ROOT/fit.log"
if [ -n "$telegram_offset" ]; then
  if ! pgrep -f "$ROOT/tools/tg_notify.py" >/dev/null; then
    nohup python3 "$ROOT/tools/tg_notify.py" --offset "$telegram_offset" >>"$ROOT/tg_notify.log" 2>&1 &
  fi
  echo "Telegram notifications are on."
else
  echo "Telegram notifications are off."
fi
echo "You can close this terminal; the run keeps going."
