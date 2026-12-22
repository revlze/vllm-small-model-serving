# Fit Round07

Gates: GSM8K>=0.57, IFEval>=0.55, MMLU-Pro>=0.3793, canary mean>=0.8

Teacher IFEval targets: 474/541 prompts covered by a strictly passing sample.

| student | ckpt | protocol | GSM8K strict | GSM8K flex | IFEval strict | MMLU-Pro | canary mean (exact) | natural min tok | pass |
|---|---|---|---|---|---|---|---|---|---|
| granite-350m | ckpt-e04 | judge-gsm8k | 0.028 | 0.028 | - | - | 0.920 (12/16) | 14 | - |
| granite-350m | ckpt-e04 | judge-ifeval | - | - | 0.113 | - | 0.920 (12/16) | 14 | - |
| granite-350m | ckpt-e04 | judge-mmlu_pro | - | - | - | 0.109 | 0.920 (12/16) | 14 | - |
| granite-350m | ckpt-e04 | judge (merged) | 0.028 | 0.028 | 0.113 | 0.109 | 0.920 (12/16) | 14 | no |
| qwen25-05b | ckpt-e04 | judge-gsm8k | 0.832 | 0.832 | - | - | 0.927 (14/16) | 73 | - |
| qwen25-05b | ckpt-e04 | judge-ifeval | - | - | 0.750 | - | 0.927 (14/16) | 73 | - |
| qwen25-05b | ckpt-e04 | judge-mmlu_pro | - | - | - | 0.974 | 0.927 (14/16) | 73 | - |
| qwen25-05b | ckpt-e04 | judge (merged) | 0.832 | 0.832 | 0.750 | 0.974 | 0.927 (14/16) | 73 | PASS |

Round 09 mixed load (granite-350m-ckpt-e04, judge counting = Qwen2.5 re-tokenization):
| run | seed | valid/s | >=243 512 | >=243 1536 | joint SLO 512 | joint SLO 1536 | TTFT p95 ms 512/1536 | TPOT p95 ms 512/1536 | pass |
|---|---|---|---|---|---|---|---|---|---|
| mask | 20261128 | 32.70 | 0.989 | 0.984 | 0.989 | 0.984 | 429.5/429.6 | 6.9/7.0 | PASS |
| mask | 20261129 | 32.47 | 0.982 | 0.978 | 0.982 | 0.978 | 407.7/407.8 | 7.2/7.1 | PASS |
| nomask | 20261128 | 20.32 | 0.532 | 0.300 | 0.532 | 0.300 | 364.0/370.7 | 18.8/31.3 | no |

Round 09 mixed load (qwen25-05b-ckpt-e04, judge counting = Qwen2.5 re-tokenization):
| run | seed | valid/s | >=243 512 | >=243 1536 | joint SLO 512 | joint SLO 1536 | TTFT p95 ms 512/1536 | TPOT p95 ms 512/1536 | pass |
|---|---|---|---|---|---|---|---|---|---|
| mask | 20261128 | 34.67 | 0.998 | 0.998 | 0.998 | 0.998 | 524.0/524.5 | 6.9/6.8 | PASS |
| mask | 20261129 | 35.18 | 0.999 | 1.000 | 0.999 | 1.000 | 543.6/544.1 | 6.5/6.6 | PASS |
| nomask | 20261128 | 15.42 | 0.388 | 0.222 | 0.388 | 0.222 | 493.9/492.7 | 10.5/52.0 | no |

Selected: {"checkpoint": "/workspace/fit-checkpoints/qwen25-05b/ckpt-e04", "student": "qwen25-05b"}
