# LLM serving under a latency and quality budget

[![CPU tests](https://github.com/revlze/vllm-small-model-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/revlze/vllm-small-model-serving/actions/workflows/ci.yml)

My work from *LLM Serving Mastery*, a ten-round course competition. Each round, a judge starts the
submitted server on an RTX 5070 Ti and measures throughput, time to first token, answer quality and
the consistency of answers under load. The model and the serving setup were free to choose.

The final submission serves a fully fine-tuned
[Qwen2.5-0.5B](https://huggingface.co/revlze/qwen2.5-0.5b-lsm-r10) on vLLM 0.29 in FP16.

## Results

Measured by the course judge and published on the
[leaderboard](https://levshaazz.github.io/llm-serving-mastery/ru/leaderboard/) (user `revlze`).

| Round | Model | Result | Place |
|---|---|---:|---:|
| 02 | Qwen2.5-0.5B, fine-tuned | 7,195 tok/s | 2 |
| 04 | Qwen2.5-0.5B, fine-tuned | 7,258 tok/s | 1 |
| 09 | SmolLM2-135M, fine-tuned | 31.98 valid answers/s | 1 |

Overall: 3rd of 25, 40 of 40 course points (checked on 22 December 2026).

Rounds 02 and 04 are scored by the geometric mean of output throughput at 32 and 64 clients. The
speed bar for Round 04 was 2,623.6 tok/s, set by the instructor's Qwen2.5-3B baseline. These two results
come from a December re-submission that the instructor accepted for the final ranking. Round 09 counts
answers per second that meet both the length and latency limits.

> **What the quality scores mean.** The models were fine-tuned on public GSM8K, MMLU-Pro and IFEval
> items, including the test items used for scoring. The instructor allowed this. Scores such as 97% on
> MMLU-Pro therefore show memorisation of the benchmark, not general ability. The throughput and
> latency results do not depend on this.

## What I built

- **Fine-tuning pipeline** ([experiments/fit_round07](experiments/fit_round07)). It renders training
  prompts with lm-eval itself, generates IFEval targets with a teacher model and filters them with the
  official checker. Training resumes from an interruption with bit-identical weights, checked by a CPU
  test. Computing the loss in checkpointed chunks fixed an out-of-memory failure on 16 GB.
- **vLLM logits processor** ([serving/lsm_visible_tokens.py](serving/lsm_visible_tokens.py)). When a
  request sets `ignore_eos`, small models emit special tokens that disappear from the visible text. The
  processor masks them for those requests only. In a local run on the same model, valid answers rose
  from 15.4 to 34.7 per second.
- **Speed screen** ([experiments/speed_screen](experiments/speed_screen)). It compared five small models
  across vLLM serving profiles before any training. Model choice changed throughput by up to 2.6x, while
  serving flags changed it by about 6% at most.
- **Local judge** ([experiments/round09_check](experiments/round09_check)). It runs the real
  `prepare.sh` and `serve.sh`, then a mixed 512/1536-token load and lm-eval. It caught a startup failure
  in the FlashInfer sampler before submission.

## What did not work

- **FlashMap speculative decoding** on Qwen3-4B was 1.8x faster in a short single-client test but about 30% slower at
  32 and 64 clients, so I rejected it ([audit](evidence/round-03/pair-4090/audit.md)).
- **Qwen3.5-2B** was 46% faster than the 3B baseline locally and scored higher on all three benchmarks.
  Its answers changed under concurrent load, though, and it failed the local consistency check
  ([analysis](evidence/round-04/qwen35-2b-comparison/ANALYSIS.md), in Russian).
- **Granite-4.0-350M** diverged during fine-tuning and scored 3% on GSM8K
  ([results](evidence/round10-fit-eval-20261205/SUMMARY.md)).

The experiment READMEs are in Russian. Raw logs and generated data bundles are not included.

## Run it

Serving needs Linux x86_64 with an NVIDIA GPU. `prepare.sh` installs the locked environment and
downloads the pinned model.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
bash prepare.sh
bash serve.sh          # OpenAI-compatible API on port 8000, model name "submission"
```

When the server is ready, run the smoke test in a second terminal:

```bash
python scripts/smoke_submission.py
```

The CPU tests run on any machine with [uv](https://docs.astral.sh/uv/). Tests that need PyTorch, vLLM or
generated data are skipped when those are missing:

```bash
uv run --no-project --python 3.12 python -m unittest discover -s tests
```

## Repository layout

| Path | Contents |
|---|---|
| `prepare.sh`, `serve.sh`, `submission.yaml` | The submission the judge runs |
| `serving/` | vLLM logits processor |
| `experiments/` | Fine-tuning pipeline, speed screen and local judge |
| `scripts/` | Smoke test and packaging of the local judge |
| `tests/` | CPU tests, run in CI |
| `evidence/` | Measured results and audits |

## Credits

The submission format, `scripts/smoke_submission.py` and the first versions of `prepare.sh` and `serve.sh`
come from the [course template](https://github.com/levshaazz/llm-serving-mastery-submission-example) by
[levshaazz](https://github.com/levshaazz). This is a trimmed export of my private course repository. I used
AI coding assistants during the work.
