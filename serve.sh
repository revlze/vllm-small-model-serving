#!/usr/bin/env bash
# The judge runs exactly this from a clean checkout of your tag.
# Contract: OpenAI-compatible server on 0.0.0.0:8000, model name "submission", streaming chat completions.
set -euo pipefail
SOURCE_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SOURCE_DIR"
: "${UV_PROJECT_ENVIRONMENT:=/runtime/.venv}"
if [[ "$UV_PROJECT_ENVIRONMENT" != /* ]]; then
  UV_PROJECT_ENVIRONMENT="$SOURCE_DIR/$UV_PROJECT_ENVIRONMENT"
fi
export UV_PROJECT_ENVIRONMENT
if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/vllm" ]]; then
  uv sync --frozen
fi
# Keep an absolute executable when the offline model link changes the cwd below.
VLLM=("$UV_PROJECT_ENVIRONMENT/bin/vllm")

MODEL_ID=revlze/qwen2.5-0.5b-lsm-r10
MODEL_REVISION=d7aff01061fcbcc356d3bfb59e91e3eaa1a07b0b
MODEL_KEY=models--revlze--qwen2.5-0.5b-lsm-r10
SNAPSHOT="${HF_HOME:-$HOME/.cache/huggingface}/hub/$MODEL_KEY/snapshots/$MODEL_REVISION"

# The judge prefetches the immutable snapshot while egress is available, then starts this script on
# an internal network. Make the Hub id resolve as a local relative path so vLLM keeps the declared
# model root in /v1/models without attempting a Hub API lookup during offline measurement.
if [[ -d "$SNAPSHOT" ]]; then
  OFFLINE_ROOT=/tmp/lsm-models
  mkdir -p "$OFFLINE_ROOT/$(dirname "$MODEL_ID")"
  ln -sfn "$SNAPSHOT" "$OFFLINE_ROOT/$MODEL_ID"
  cd "$OFFLINE_ROOT"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

# Model Runner V2 requires UVA-backed host buffers. CUDA on WSL2 does not expose that facility, so
# use vLLM's supported V1 runner there; native Linux keeps the v0.29 default.
if [[ -n "${WSL_INTEROP:-}" || "$(uname -r)" == *[Mm]icrosoft* ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=0
fi
# FlashInfer's sampler is JIT-built and fails on SM 12.x when the host CUDA toolkit is older than 12.9.
# Greedy judge requests do not need it; the fit evaluation measured this checkpoint with it disabled.
export VLLM_USE_FLASHINFER_SAMPLER=0

# ignore_eos requests: mask special tokens so forced generations stay visible text
# (serving/lsm_visible_tokens.py). Custom logits processors run only on the V1 model runner; vLLM
# would fall back to it anyway, the variable makes that explicit and stable.
export PYTHONPATH="$SOURCE_DIR/serving${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=0

# Round 10: the flags the fit pipeline evaluated (lm-eval, canary) and measured (judge mixed load) this checkpoint with.
exec "${VLLM[@]}" serve "$MODEL_ID" \
  --revision "$MODEL_REVISION" \
  --served-model-name submission \
  --host 0.0.0.0 --port 8000 \
  --dtype half \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --generation-config vllm \
  --seed 20261115 \
  --logits-processors lsm_visible_tokens:VisibleTokensLogitsProcessor \
  "$@"
