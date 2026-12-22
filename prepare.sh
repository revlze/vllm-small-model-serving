#!/usr/bin/env bash
# Networked bootstrap phase. The scored server starts later on an internal Docker network.
set -euo pipefail
cd "$(dirname "$0")"
: "${UV_PROJECT_ENVIRONMENT:=/runtime/.venv}"
export UV_PROJECT_ENVIRONMENT
uv sync --frozen
uv run --frozen python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="revlze/qwen2.5-0.5b-lsm-r10",
    revision="d7aff01061fcbcc356d3bfb59e91e3eaa1a07b0b",
)
PY
