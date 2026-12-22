# Round 09 pre-check (2026-11-28)

Pod: NVIDIA GeForce RTX 5070 Ti, driver 595.99.02, AMD EPYC 7713 64-Core Processor. Bundle round09-check.zip sha256
d3287fe5f129fc1448119db8fdf5413467ef119f0b8e1d5c437ff5f2429e7bf8 (working-tree serve.sh with
serving/lsm_visible_tokens.py, model revlze/smollm2-135m-round07 @ 2882c056). Thresholds round09-thresholds-v6.
Archive results.tar.gz sha256 afe79b68df774a96e09fedb688f561d3660d16b7a0d23be465a453faf6df4f65.

prepare.sh ok; serve.sh ready in 267.1 s (cold torch.compile/CUDA-graph cache); vLLM accepted
logits_processors ['lsm_visible_tokens:VisibleTokensLogitsProcessor']; smoke passed.

Mixed load (64 clients, 512/1536 Qwen2.5 tokens 3:1, 10 s warm-up + 60 s, 256 tokens, ignore_eos).
Shares are 512/1536; verdict usage / model_retok / common_retok.

| seed | T | attempts | errors | TTFT p95 ms | TPOT p95 ms | >=243 usage | >=243 model retok | >=243 Qwen2.5 retok | goodput/s usage / Qwen | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261128 | 0 | 2240 | 0.000 | 208/210 | 6.6/6.6 | 1.000/1.000 | 0.999/0.993 | 0.626/0.634 | 37.3 / 23.4 | PASS / PASS / FAIL |
| 20261128 | 1 | 2176 | 0.000 | 231/236 | 6.8/6.8 | 1.000/1.000 | 0.999/1.000 | 0.712/0.734 | 36.3 / 26.0 | PASS / PASS / FAIL |
| 20261129 | 0 | 2176 | 0.000 | 167/177 | 6.8/6.8 | 1.000/1.000 | 0.998/0.998 | 0.624/0.614 | 36.3 / 22.5 | PASS / PASS / FAIL |
| 20261129 | 1 | 2126 | 0.000 | 230/226 | 6.9/6.9 | 1.000/1.000 | 1.000/1.000 | 0.713/0.719 | 35.4 / 25.4 | PASS / PASS / FAIL |

lm-eval 0.4.13 full sets, max_gen_toks=1024 (gates 0.57 / 0.55 / 0.3793):

| protocol | GSM8K strict | IFEval strict | MMLU-Pro | pass |
|---|---|---|---|---|
| chat-default | 1.000 | 0.863 | 1.000 | True |
| chat-0shot | 1.000 | 0.867 | 1.000 | True |
