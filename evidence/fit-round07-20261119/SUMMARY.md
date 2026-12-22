# Fit Round07

Gates: GSM8K>=0.4905, IFEval>=0.522, MMLU-Pro>=0.3793, canary mean>=0.8

Teacher IFEval targets: 474/541 prompts covered by a strictly passing sample.

| student | ckpt | protocol | GSM8K strict | GSM8K flex | IFEval strict | MMLU-Pro | canary mean (exact) | natural min tok | pass |
|---|---|---|---|---|---|---|---|---|---|
| smollm2-135m | ckpt-e04 | chat-0shot | 0.838 | 0.838 | 0.562 | 0.970 | 0.812 (10/16) | 33 | PASS |
| smollm2-135m | ckpt-e04 | chat-default | 0.837 | 0.837 | 0.564 | 0.973 | 0.812 (10/16) | 33 | PASS |
| smollm2-135m | ckpt-e07 | chat-0shot | 0.975 | 0.975 | 0.806 | 0.999 | 0.795 (8/16) | 25 | PASS |
| smollm2-135m | ckpt-e07 | chat-default | 0.989 | 0.989 | 0.804 | 0.999 | 0.795 (8/16) | 25 | PASS |
| smollm2-135m | ckpt-e10 | chat-0shot | 1.000 | 1.000 | 0.863 | 1.000 | 0.854 (7/16) | 28 | PASS |
| smollm2-135m | ckpt-e10 | chat-default | 1.000 | 1.000 | 0.863 | 1.000 | 0.854 (7/16) | 28 | PASS |

Speed (GuideLLM c32/c64, same protocol as speed screen):
- smollm2-135m-ckpt-e10: S=16614 (c32 13937, c64 19806), TTFT64 p95 0.14904093742370605, status complete 

Selected: {"checkpoint": "/workspace/fit-checkpoints/smollm2-135m/ckpt-e10", "student": "smollm2-135m"}
