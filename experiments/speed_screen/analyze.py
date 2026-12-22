"""Summarize speed-screen receipts, GuideLLM 0.7.4 reports and 1 Hz host telemetry."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
SOMEPATT_JUDGE_S = 6315.7  # Round06 leaderboard, Qwen3.5-0.8B fine-tune, diagnostic S
REFERENCE_JUDGE_S = 2670.891604  # Round06 reference Qwen2.5-3B FP16


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_metrics(path, tokenizer=None, pool_size=None, duration_s=30):
    raw = json.loads(Path(path).read_text())
    if len(raw.get("benchmarks", [])) != 1:
        raise ValueError("expected one GuideLLM benchmark")
    bench = raw["benchmarks"][0]
    metrics = bench["metrics"]
    totals = metrics["request_totals"]
    throughput = metrics["output_tokens_per_second"]["successful"]["mean"]
    ttft = metrics["time_to_first_token_ms"]["successful"]["percentiles"]["p95"]
    if not (finite(throughput) and finite(ttft)):
        raise ValueError("missing throughput or TTFT")
    successful = bench["requests"]["successful"] or []
    usage = [r["output_metrics"]["text_tokens"] for r in successful]
    result = dict(tok_s=throughput, ttft_p95_s=ttft / 1000,
                  ttft_p50_s=metrics["time_to_first_token_ms"]["successful"]["percentiles"]["p50"] / 1000,
                  itl_p50_ms=metrics["inter_token_latency_ms"]["successful"]["percentiles"]["p50"],
                  requests_ok=totals["successful"], requests_errored=totals["errored"],
                  requests_incomplete=totals["incomplete"], requests_total=totals["total"],
                  error_rate=totals["errored"] / totals["total"] if totals["total"] else 1.0,
                  measured_s=bench["duration"],
                  usage_tokens_min=min(usage) if usage else None,
                  usage_tokens_mean=statistics.fmean(usage) if usage else None)
    retained = [r for kind in ("successful", "incomplete", "errored") for r in (bench["requests"][kind] or [])]
    starts = [r["request_start_time"] for r in retained if finite(r.get("request_start_time"))]
    ends = [r["request_end_time"] for r in retained if finite(r.get("request_end_time"))]
    active = max(ends) - min(starts) if starts and ends else 0.0
    latencies = [r["request_latency"] for r in successful if finite(r.get("request_latency"))]
    concurrency = int(Path(path).stem.split("-c")[-1])
    result.update(retained_requests=len(retained), active_span_s=active,
                  latency_estimate_tok_s=concurrency * statistics.fmean(usage) / statistics.fmean(latencies)
                  if latencies and usage else None)
    # v1 bug: a fast model drained the prompt pool before the window ended; GuideLLM then divides by the
    # whole window and under-reports throughput. Such a measurement is invalid, not slow.
    result["pool_exhausted"] = bool((pool_size and len(retained) >= pool_size) or active < 0.85 * duration_s)
    if tokenizer is not None and successful:
        # The judge ships Qwen2.5-3B as its speed tokenizer. If it ever counts text instead of usage,
        # models with a different vocabulary get a different token count for the same 256 tokens.
        counts = [len(tokenizer(r.get("output") or "", add_special_tokens=False)["input_ids"]) for r in successful]
        result.update(qwen25_tokens_mean=statistics.fmean(counts), qwen25_tokens_min=min(counts),
                      qwen25_to_usage_ratio=statistics.fmean(counts) / result["usage_tokens_mean"])
    return result


def telemetry(path):
    phases = {}
    if not Path(path).exists():
        return phases
    for line in Path(path).read_text().splitlines():
        sample = json.loads(line)
        bucket = phases.setdefault(sample["phase"], dict(gpu=[], server=[], client=[], top=[]))
        if "gpu" in sample and finite(sample["gpu"].get("util_pct")):
            bucket["gpu"].append(sample["gpu"]["util_pct"])
        for name in ("server", "client"):
            if name in sample["cpu"]:
                bucket[name].append(sample["cpu"][name]["cpu_pct"])
        if "server" in sample["cpu"] and sample["cpu"]["server"]["top"]:
            bucket["top"].append(sample["cpu"]["server"]["top"][0])
    result = {}
    for phase, bucket in phases.items():
        # Skip the first second of a phase: CPU deltas straddle the previous phase.
        trim = lambda xs: xs[1:] if len(xs) > 2 else xs
        busiest = max(trim(bucket["top"]), key=lambda t: t["cpu_pct"], default=None)
        result[phase] = dict(
            gpu_util_mean=round(statistics.fmean(trim(bucket["gpu"])), 1) if bucket["gpu"] else None,
            server_cpu_mean=round(statistics.fmean(trim(bucket["server"])), 1) if bucket["server"] else None,
            client_cpu_mean=round(statistics.fmean(trim(bucket["client"])), 1) if bucket["client"] else None,
            busiest_server_process=busiest)
    return result


def pool_size(data):
    path = HERE / data
    if not path.is_file():
        return None
    with path.open() as stream:
        return sum(1 for _ in stream)


def summarize_run(folder, tokenizer=None, duration_s=30):
    receipt = json.loads((folder / "receipt.json").read_text())
    size = pool_size(receipt["data"]) if receipt.get("data") else None
    row = dict(run=receipt["run"], model=receipt["model"], profile=receipt["profile"], phase=receipt["phase"],
               status=receipt["status"], error=receipt.get("error"), startup_s=receipt.get("startup_s"),
               sanity=receipt.get("sanity"), loads={}, S=None, telemetry=telemetry(folder / "telemetry.jsonl"))
    for concurrency in ("32", "64"):
        path = folder / f"load-c{concurrency}.json"
        if path.exists():
            try:
                row["loads"][concurrency] = load_metrics(path, tokenizer, size, duration_s)
            except Exception as error:
                row["loads"][concurrency] = dict(error=f"{type(error).__name__}: {error}")
    values = [row["loads"].get(c, {}).get("tok_s") for c in ("32", "64")]
    estimates = [row["loads"].get(c, {}).get("latency_estimate_tok_s") for c in ("32", "64")]
    row["S_latency_estimate"] = math.sqrt(estimates[0] * estimates[1]) if all(finite(v) for v in estimates) else None
    row["pool_exhausted"] = any(row["loads"].get(c, {}).get("pool_exhausted") for c in ("32", "64"))
    canary = receipt.get("canary")
    if canary:
        row["canary"] = {k: v for k, v in canary.items() if k not in ("idle", "loaded")}
    if row["pool_exhausted"]:
        row["error"] = (row["error"] or "") + " prompt pool exhausted: S invalid, see S_latency_estimate"
    elif receipt["status"] == "complete" and all(finite(v) for v in values):
        row["S"] = math.sqrt(values[0] * values[1])
        row["ttft64_p95_s"] = row["loads"]["64"]["ttft_p95_s"]
        row["gates_proxy"] = dict(
            ttft64_le_0_8=row["ttft64_p95_s"] <= 0.8,
            errors_le_1pct=all(row["loads"][c]["error_rate"] <= 0.01 for c in ("32", "64")),
            usage_tokens_ge_243=all((row["loads"][c]["usage_tokens_min"] or 0) >= 243 for c in ("32", "64")),
            sanity_ok=not (row["sanity"] or {}).get("suspicious", True))
    return row


def canary_cell(canary):
    if not canary:
        return "-"
    if "error" in canary:
        return "error"
    return f"{canary['mean_similarity']:.3f} ({canary['exact_pairs']}/{canary['pairs']})"


def render(summary):
    rows = sorted(summary["runs"], key=lambda r: (r["S"] or -1), reverse=True)
    lines = ["# Speed screen", "",
             f"GPU: {summary['hardware'].get('gpu')} | CPU: {summary['hardware'].get('cpu_model')} "
             f"({summary['hardware'].get('cpu_count')} threads) | driver {summary['hardware'].get('driver')}", "",
             "Judge Round06: somepatt (Qwen3.5-0.8B) S=6315.7, reference Qwen2.5-3B S=2670.9. "
             "Local S is a proxy; compare models against the local qwen35-08b/base row, not against judge numbers.", "",
             "| phase | model | profile | S | S lat-est | c32 | c64 | TTFT64 p95 | GPU% c64 | srv CPU% c64 | busiest proc c64 | q25/usage | canary sim (exact) | sanity | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        l32, l64 = r["loads"].get("32", {}), r["loads"].get("64", {})
        t64 = r["telemetry"].get("c64", {})
        busiest = t64.get("busiest_server_process") or {}
        fmt = lambda v, p=0: "-" if not finite(v) else f"{v:.{p}f}"
        sanity = r.get("sanity") or {}
        lines.append("| " + " | ".join([
            r["phase"], r["model"], r["profile"], fmt(r["S"]), fmt(r.get("S_latency_estimate")),
            fmt(l32.get("tok_s")), fmt(l64.get("tok_s")),
            fmt(r.get("ttft64_p95_s"), 3), fmt(t64.get("gpu_util_mean")), fmt(t64.get("server_cpu_mean")),
            f"{busiest.get('comm', '-')} {fmt(busiest.get('cpu_pct'))}", fmt(l64.get("qwen25_to_usage_ratio"), 2),
            canary_cell(r.get("canary")),
            "BAD" if sanity.get("suspicious") else ("ok" if sanity else "-"),
            r["status"] + (f": {r['error'][:60]}" if r.get("error") else "")]) + " |")
    calib = next((r for r in rows if r["model"] == "qwen35-08b" and r["profile"] == "base" and r["S"]), None)
    if calib:
        lines += ["", f"Calibration: local qwen35-08b/base S={calib['S']:.0f}; judge somepatt S={SOMEPATT_JUDGE_S}. "
                  f"Ratio judge/local={SOMEPATT_JUDGE_S / calib['S']:.2f} (assumes his serving flags ~ our base)."]
    lines += ["", "Sanity texts:"]
    for r in rows:
        if r.get("sanity") and r["profile"] in ("base", "bf16"):
            lines.append(f"- {r['model']}/{r['profile']}: {json.dumps(r['sanity']['text'][:160], ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def main(output):
    output = Path(output)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(HERE / "bundle/speed-tokenizer"), local_files_only=True)
    except Exception:
        tokenizer = None
    saved = output / "config.json"
    duration = json.loads(saved.read_text())["load"]["duration_s"] if saved.exists() else 30
    runs = [summarize_run(folder, tokenizer, duration) for folder in sorted((output / "runs").iterdir())
            if (folder / "receipt.json").exists()]
    hardware = json.loads((output / "hardware.json").read_text()) if (output / "hardware.json").exists() else {}
    summary = dict(hardware=hardware, runs=runs, retokenized=tokenizer is not None,
                   judge_reference=dict(somepatt_round06_S=SOMEPATT_JUDGE_S, reference_round06_S=REFERENCE_JUDGE_S))
    (output / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    (output / "SUMMARY.md").write_text(render(summary))
    return summary


if __name__ == "__main__":
    main(sys.argv[1])
