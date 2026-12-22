# Speed screen

GPU: NVIDIA GeForce RTX 5070 Ti | CPU: AMD EPYC 7513 32-Core Processor (64 threads) | driver 615.71.09

Judge Round06: somepatt (Qwen3.5-0.8B) S=6315.7, reference Qwen2.5-3B S=2670.9. Local S is a proxy; compare models against the local qwen35-08b/base row, not against judge numbers.

| phase | model | profile | S | S lat-est | c32 | c64 | TTFT64 p95 | GPU% c64 | srv CPU% c64 | busiest proc c64 | q25/usage | canary sim (exact) | sanity | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| screen | smollm2-135m | mnbt8k | 16517 | 16591 | 13896 | 19633 | 0.162 | 76 | 143 | vllm 106 | 0.95 | - | ok | complete |
| confirm | smollm2-135m | mnbt8k | 16451 | 16547 | 13683 | 19779 | 0.157 | 73 | 143 | vllm 102 | 0.95 | - | ok | complete |
| confirm | smollm2-135m | rust | 15944 | 15982 | 13489 | 18846 | 0.122 | 69 | 186 | vllm-rs 180 | 0.95 | - | ok | complete |
| screen | smollm2-135m | si8-api4 | 15922 | 15969 | 13420 | 18891 | 0.203 | 76 | 202 | VLLM::EngineCor 109 | 0.95 | - | ok | complete |
| screen | smollm2-135m | rust | 15880 | 15906 | 13413 | 18800 | 0.129 | 68 | 185 | vllm-rs 188 | 0.95 | - | ok | complete |
| confirm | smollm2-135m | si8-api4 | 15874 | 15912 | 13461 | 18720 | 0.195 | 74 | 200 | VLLM::EngineCor 108 | 0.95 | - | ok | complete |
| screen | smollm2-135m | api4 | 15846 | 15875 | 13416 | 18715 | 0.145 | 70 | 224 | VLLM::EngineCor 111 | 0.95 | - | ok | complete |
| screen | smollm2-135m | si8 | 15617 | 15625 | 13105 | 18610 | 0.225 | 72 | 129 | VLLM::EngineCor 98 | 0.95 | - | ok | complete |
| screen | smollm2-135m | base | 15572 | 15581 | 13218 | 18344 | 0.237 | 72 | 148 | vllm 103 | 0.95 | 1.000 (8/8) | ok | complete |
| screen | qwen25-05b | rust | 13797 | 13889 | 10658 | 17861 | 0.138 | 74 | 132 | vllm-rs 116 | 0.99 | - | ok | complete |
| screen | qwen25-05b | api4 | 13638 | 13695 | 10456 | 17787 | 0.224 | 78 | 215 | VLLM::EngineCor 93 | 0.99 | - | ok | complete |
| screen | qwen25-05b | si8-api4 | 13490 | 13561 | 10401 | 17496 | 0.211 | 74 | 166 | VLLM::EngineCor 99 | 0.99 | - | ok | complete |
| screen | qwen25-05b | base | 13265 | 13284 | 10381 | 16952 | 0.356 | 73 | 136 | vllm 114 | 0.99 | 0.877 (5/8) | ok | complete |
| screen | qwen25-05b | mnbt8k | 13236 | 13253 | 10307 | 16995 | 0.351 | 71 | 133 | vllm 113 | 0.99 | - | ok | complete |
| screen | qwen25-05b | si8 | 13144 | 13208 | 10208 | 16924 | 0.318 | 76 | 115 | VLLM::EngineCor 90 | 0.99 | - | ok | complete |
| screen | lfm2-350m | rust | 11417 | 11420 | 9299 | 14017 | 0.096 | 42 | 148 | VLLM::EngineCor 107 | 0.98 | - | ok | complete |
| screen | lfm2-350m | base | 11394 | 11356 | 9315 | 13935 | 0.247 | 42 | 144 | VLLM::EngineCor 106 | 0.98 | 0.950 (6/8) | ok | complete |
| screen | lfm2-350m | mnbt8k | 11230 | 11212 | 9216 | 13685 | 0.271 | 42 | 142 | VLLM::EngineCor 105 | 0.98 | - | ok | complete |
| screen | lfm2-350m | si8 | 11220 | 11291 | 9058 | 13899 | 0.271 | 46 | 133 | VLLM::EngineCor 107 | 0.98 | - | ok | complete |
| screen | lfm2-350m | api4 | 11005 | 11037 | 8869 | 13655 | 0.192 | 40 | 230 | VLLM::EngineCor 108 | 0.98 | - | ok | complete |
| screen | lfm2-350m | si8-api4 | 10997 | 11042 | 8928 | 13544 | 0.146 | 43 | 172 | VLLM::EngineCor 111 | 0.98 | - | ok | complete |
| screen | smollm2-360m | rust | 9960 | 9950 | 8672 | 11439 | 0.180 | 78 | 141 | vllm-rs 133 | 0.95 | - | ok | complete |
| screen | smollm2-360m | si8-api4 | 9902 | 9896 | 8596 | 11406 | 0.171 | 78 | 127 | VLLM::EngineCor 71 | 0.95 | - | ok | complete |
| screen | smollm2-360m | api4 | 9893 | 9880 | 8582 | 11405 | 0.219 | 78 | 174 | VLLM::EngineCor 71 | 0.95 | - | ok | complete |
| screen | smollm2-360m | base | 9872 | 9888 | 8551 | 11398 | 0.306 | 78 | 105 | vllm 78 | 0.95 | 0.969 (7/8) | ok | complete |
| screen | smollm2-360m | mnbt8k | 9779 | 9796 | 8443 | 11327 | 0.349 | 74 | 98 | vllm 82 | 0.95 | - | ok | complete |
| screen | smollm2-360m | si8 | 9708 | 9728 | 8332 | 11311 | 0.360 | 81 | 93 | VLLM::EngineCor 68 | 0.95 | - | ok | complete |
| screen | qwen35-08b | base | 6430 | 6383 | 5743 | 7200 | 0.300 | 74 | 111 | VLLM::EngineCor 98 | 0.98 | 0.990 (6/8) | ok | complete |
| screen | qwen35-08b | bf16 | 6140 | 6114 | 5504 | 6850 | 0.269 | 72 | 106 | VLLM::EngineCor 98 | 0.98 | 0.710 (1/8) | ok | complete |

Calibration: local qwen35-08b/base S=6430; judge somepatt S=6315.7. Ratio judge/local=0.98 (assumes his serving flags ~ our base).

Sanity texts:
- smollm2-135m/base: "The sea is a vast and mysterious realm that stretches across the globe, teeming with life and mystery. It is a place where the laws of physics and the laws of n"
- qwen25-05b/base: "The sea is vast and boundless, a vast expanse of blue and white, where the waves crash against the shore, and the sun sets behind the horizon, casting a golden "
- lfm2-350m/base: "The sea is a vast and mysterious expanse that stretches endlessly out to the horizon, teeming with life and providing a source of endless wonder and inspiration"
- smollm2-360m/base: "The sea is a vast and mysterious body of water that covers about 71% of the Earth's surface. It is a place of incredible beauty and power, with waves crashing a"
- qwen35-08b/base: "The vast ocean stretches endlessly across the horizon, acting as a silent guardian that shapes the world's landscapes and sustains countless marine life."
- qwen35-08b/bf16: "The vast ocean stretches endlessly across the horizon, acting as a silent guardian that shapes the world's landscapes and sustains countless marine life."
