# RTX 4090: Qwen3-4B FP8 / FlashMap8

Observed run: 2026-10-22 16:17:24–16:33:33 UTC, 969.23 seconds including setup.
Both arms completed 100 GSM8K, 100 strict IFEval and 100 MMLU-Pro requests.
All 300 IDs/document hashes match; counts were recomputed from retained answers.

| Metric | Qwen3 control | FlashMap8 |
|---|---:|---:|
| c32 median tok/s | 2728.14 | 2159.08 |
| c64 median tok/s | 3728.37 | 2312.98 |
| Geomean c32/c64 tok/s | 3189.28 | 2234.70 |
| c1 short diagnostic tok/s | 140.09 | 250.19 |
| GSM8K correct/100 | 75 | 71 |
| Strict IFEval correct/100 | 80 | 84 |
| MMLU-Pro correct/100 | 56 | 58 |

FlashMap throughput ratio is 0.70069 under the target concurrent workload.
c1 ratio is 1.78588, but only 8/13 measured attempts in a 12-second measurement window.
API checks 21/21 in both arms. Canary exact idle/load equality: 95% control, 85% FlashMap.
Canary correctness uses exact formatting: e.g. a correct full arithmetic expression fails
when the required answer is only an integer. These are not semantic canary scores.

Audit correction: load reports contain zero entries in `errored`. Every `incomplete`
entry is `cancelled`, `Request was cancelled`, finalized about 4 seconds after the
measurement window ends, coinciding with max-duration shutdown after cooldown.
The current parser counts some of these as measured errors because their requests
started before measurement ended. Thus the report's 2.7–11.8% error figures must not
be presented as observed server failures. Original raw records and decision are unchanged.
The throughput loss remains in both repeats and c32 has zero measured errors.
Observed prompt usage is 524 tokens with chat template, despite the 512 synthetic setting;
all retained successful load responses have 256 output tokens.

Peak allocated GPU memory: 23790 MiB on a 24564-MiB RTX 4090. vLLM preallocates its cache;
this does not establish the minimum VRAM requirement or 16-GB compatibility.
Quality differences are small-sample observations, not proof of general improvement/degradation.
Current FlashMap8 FP8 configuration is not selected for c32/c64. Other settings remain untested.

Archive SHA256 and recomputed details: audit.json. Original archive remains in Downloads.
