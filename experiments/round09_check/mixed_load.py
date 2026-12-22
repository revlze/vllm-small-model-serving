"""Round 09/10 mixed-length load against a running submission, following the judge's method.

Thresholds (round-10-thresholds.json v6, same numbers as Round 09): 64 concurrent clients, inputs of 512
(weight 3) or 1536 (weight 1) judge tokens, 10 s warm-up, fixed 60 s window, 256-token output limit, 45 s
timeout. Per input length: >= 90% of attempts with >= 243 visible output tokens, >= 75% with >= 243 tokens,
TTFT <= 800 ms and TPOT <= 30 ms on the same response; errors and timeouts count as attempts; >= 128 long attempts;
transport errors <= 1%; >= 12 valid responses/s completed in the window (warm-up requests count).

Method from round-09-10-reproduction.json (2026-12-05):
- judge tokenizer Qwen/Qwen2.5-3B-Instruct@aa8e725; corpus Salesforce/wikitext wikitext-103-raw-v1 train
  @b08601e; prompt text = "Summarize the following text in detail." + two newlines + a corpus fragment, whose
  re-encoded length must be within +-8 of the target and first 64 token IDs must be new;
- one user message, content = [{"type": "text", "text": ...}], no system message; fields model, stream=true,
  temperature, ignore_eos=true, max_completion_tokens=256 and a seed derived from the request text; no
  stream_options;
- TTFT = request start -> first delta.content with a non-whitespace character; TPOT = (t_last - t_first) /
  (N - 1), t_last = arrival of the last such fragment, N = judge tokens of the visible text after .strip()
  with add_special_tokens=False; completion time = [DONE];
- visible length = the same N (verdict "common_retok"); "model_retok" counts with the model tokenizer for
  comparison only.

Runs in the tools venv (needs `tokenizers`/`transformers` for prompt building and re-tokenization).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import math
import random
import threading
import time
import urllib.parse
from collections import Counter
from pathlib import Path

COUNTS = ("model_retok", "common_retok")  # common_retok is the judge's count
INSTRUCTION = "Summarize the following text in detail."
LENGTH_TOLERANCE = 8
NS_PER_SECOND = 1_000_000_000


# ---------------------------------------------------------------- prompts

def prompt_text(fragment):
    return f"{INSTRUCTION}\n\n{fragment}"


def request_order(rng, count, lengths, weights):
    # mixed.input.request_mix: form whole shuffled blocks, taking a prefix of the last block if needed.
    block = [length for length, weight in zip(lengths, weights, strict=True) for _ in range(weight)]
    if not block:
        raise ValueError("request mix weights must produce a nonempty block")
    order = []
    while len(order) < count:
        rng.shuffle(block)
        order.extend(block)
    return order[:count]


def build_prompts(encode, decode, pool_path, seed, order, tolerance=LENGTH_TOLERANCE):
    """Build (target length, text) prompts in the requested order from the shuffled source pool."""
    if not order:
        return []
    # mixed.input.construction: treat shuffled lines as one corpus. Start each candidate at a
    # line boundary and continue across newline-separated eligible lines as needed.
    lines = []
    with open(pool_path, encoding="utf-8") as stream:
        for raw in stream:
            line = json.loads(raw)["text"].strip()
            if len(line) > 200 and not line.startswith("="):
                lines.append(line)
    random.Random(seed).shuffle(lines)
    ids, offsets = [], []
    for line in lines:
        offsets.append(len(ids))
        ids.extend(encode(line + "\n"))

    overhead = len(encode(prompt_text("")))
    prompts = []
    prefixes = set()
    # mixed.input.construction: track one prefix set across both lengths and both phases.
    for start in offsets:
        length = order[len(prompts)]
        text = prompt_text(decode(ids[start:start + length - overhead]))
        encoded = encode(text)
        prefix = tuple(encoded[:64])
        if abs(len(encoded) - length) > tolerance or prefix in prefixes:
            continue
        prefixes.add(prefix)
        prompts.append((length, text))
        if len(prompts) == len(order):
            return prompts
    built = Counter(length for length, _ in prompts)
    raise ValueError(f"{len(lines)} eligible source lines exhausted: built {dict(built)}, "
                     f"requested {dict(Counter(order))}; next target {order[len(prompts)]}")


def request_seed(text):
    """mixed.request.request_seed_calculation: first four SHA-256 bytes of the UTF-8 prompt."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


# ---------------------------------------------------------------- client

def stream_chat(base_url, body, timeout, *, started_ns=None):
    """One streaming chat request. Returns a record; never raises."""
    url = urllib.parse.urlsplit(base_url)
    # mixed.measurement.clock: use monotonic nanoseconds, converting durations to seconds for scoring.
    if started_ns is None:
        started_ns = time.monotonic_ns()
    record = dict(started=started_ns, ttft=None, last=None, finished=None, text="", error=None, chunks=0)
    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", body=json.dumps(body),
                           headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            record["error"] = f"http {response.status}: {response.read(300).decode(errors='replace')}"
            return record
        parts = []
        for raw in response:
            arrival_ns = time.monotonic_ns()
            elapsed = (arrival_ns - started_ns) / NS_PER_SECOND
            if elapsed > timeout:
                record["error"] = "timeout"
                break
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                # mixed.measurement.completion: capture the frame arrival before closing the connection.
                record["finished"] = arrival_ns
                break
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            # mixed.measurement.response_text: only choices[0].delta.content contributes.
            content = (choices[0].get("delta") or {}).get("content") if choices else None
            if content:
                record["chunks"] += 1
                parts.append(content)
                if content.strip():
                    if record["ttft"] is None:
                        record["ttft"] = elapsed
                    record["last"] = elapsed
        record["text"] = "".join(parts)
        if record["finished"] is None and record["error"] is None:
            record["error"] = "stream ended without [DONE]"
    except (OSError, http.client.HTTPException, ValueError) as error:
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    finally:
        connection.close()
    return record


def request_body(text, policy, temperature, model="submission"):
    """The judge's request: one user message with a text content part, no stream_options."""
    return dict(model=model, messages=[dict(role="user", content=[dict(type="text", text=text)])], stream=True,
                temperature=temperature, ignore_eos=True, max_completion_tokens=policy["output_tokens"],
                seed=request_seed(text))


def run_load(base_url, warmup_prompts, measure_prompts, policy, temperature, model="submission", client=stream_chat):
    """Closed-loop load: `concurrency` workers issue requests until warm-up + window ends."""
    concurrency, warmup, window = policy["concurrency"], policy["warmup_s"], policy["window_s"]
    orders = {"warmup": warmup_prompts, "measurement": measure_prompts}
    cursors = dict.fromkeys(orders, 0)
    lock, records, exhausted = threading.Lock(), [], set()
    t0 = time.monotonic_ns()

    def worker():
        while True:
            with lock:
                # mixed.input.request_mix and mixed.measurement.per_length_denominator:
                # issue in reservation order and use that same start time to select and score the phase.
                started_ns = time.monotonic_ns()
                elapsed = (started_ns - t0) / NS_PER_SECOND
                if elapsed >= warmup + window:
                    return
                phase = "warmup" if elapsed < warmup else "measurement"
                index = cursors[phase]
                if index == len(orders[phase]):
                    exhausted.add(phase)
                    return
                cursors[phase] += 1
            length, text = orders[phase][index]
            record = client(base_url, request_body(text, policy, temperature, model), policy["request_timeout_s"],
                            started_ns=started_ns)
            record.update(length=length, prompt_index=index, prompt_phase=phase)
            with lock:
                records.append(record)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # mixed.input.construction: report an insufficient schedule instead of repeating accepted prefixes.
    if exhausted:
        raise ValueError(f"prompt orders exhausted: {', '.join(sorted(exhausted))}; attempted {cursors}")
    for record in records:
        for key in ("started", "finished"):
            if record[key] is not None:
                record[key] = (record[key] - t0) / NS_PER_SECOND
    return records


# ---------------------------------------------------------------- scoring

def add_counts(records, model_count, common_count):
    """Visible length and TPOT as the judge computes them: judge tokens of the stripped visible text,
    TPOT = (t_last - t_first) / (N - 1) over fragments with a non-whitespace character."""
    for record in records:
        visible = record["text"].strip()
        # mixed.measurement.output_token_count: counting applies only to error-free, nonempty trimmed text.
        record["counts"] = (dict(model_retok=model_count(visible), common_retok=common_count(visible))
                            if visible and record["error"] is None else dict.fromkeys(COUNTS, 0))
        tokens = record["counts"]["common_retok"]
        record["tpot"] = ((record["last"] - record["ttft"]) / (tokens - 1)
                          if record["ttft"] is not None and record.get("last") is not None and tokens > 1 else None)
    return records


def score(records, policy, gates_passed=None):
    """Verdict per visible-token counting method. Times are seconds since load start."""
    w0, w1 = policy["warmup_s"], policy["warmup_s"] + policy["window_s"]
    lengths = policy["prompt_lengths"]
    attempts = [r for r in records if w0 <= r["started"] < w1]
    # mixed.measurement.goodput: [DONE] must arrive inside the half-open window.
    completed = [r for r in records if r["finished"] is not None and w0 <= r["finished"] < w1]

    def slo(r):
        return (r["error"] is None and r["ttft"] is not None and r["tpot"] is not None
                and r["ttft"] * 1000 <= policy["max_ttft_ms"] and r["tpot"] * 1000 <= policy["max_tpot_ms"])

    def visible(r, method):
        value = r["counts"][method]
        return r["error"] is None and value is not None and value >= policy["min_visible_tokens"]

    per_length = {}
    for length in lengths:
        rows = [r for r in attempts if r["length"] == length]
        share = lambda ok: sum(map(ok, rows)) / len(rows) if rows else 0.0  # noqa: E731
        per_length[str(length)] = dict(
            attempts=len(rows),
            errors=sum(r["error"] is not None for r in rows),
            # mixed.gates.min_joint_slo_share_per_length: length, TTFT and TPOT on the same response.
            slo_share={m: share(lambda r, m=m: visible(r, m) and slo(r)) for m in COUNTS},
            visible_share={m: share(lambda r, m=m: visible(r, m)) for m in COUNTS},
            ttft_p95_ms=percentile([r["ttft"] * 1000 for r in rows if r["ttft"] is not None], 95),
            tpot_p95_ms=percentile([r["tpot"] * 1000 for r in rows if r["tpot"] is not None], 95))
    error_rate = sum(r["error"] is not None for r in attempts) / len(attempts) if attempts else 1.0
    long_attempts = per_length[str(max(lengths))]["attempts"]
    verdicts = {}
    for method in COUNTS:
        goodput = sum(slo(r) and visible(r, method) for r in completed) / policy["window_s"]
        checks = dict(
            visible_share=all(v["visible_share"][method] >= policy["min_visible_share"] for v in per_length.values()),
            slo_share=all(v["slo_share"][method] >= policy["min_slo_share"] for v in per_length.values()),
            error_rate=error_rate <= policy["max_error_rate"],
            long_attempts=long_attempts >= policy["min_long_attempts"],
            goodput=goodput >= policy["full_credit_goodput"])
        verdicts[method] = dict(goodput=goodput, checks=checks, passed=all(checks.values()))
    return dict(attempts=len(attempts), completed_in_window=len(completed), error_rate=error_rate,
                per_length=per_length, verdicts=verdicts,
                errors_sample=sorted({r["error"] for r in attempts if r["error"]})[:5])


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)  # nearest rank
    return values[max(0, math.ceil(q / 100 * len(values)) - 1)]


# ---------------------------------------------------------------- main

def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--common-tokenizer", type=Path, required=True)
    parser.add_argument("--model-tokenizer", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--prompts", type=int, default=4000, help="prompt capacity per phase")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    thresholds = json.loads(args.thresholds.read_text())
    policy = dict(thresholds["mixed"], max_error_rate=thresholds["max_error_rate"])
    common, model = load_tokenizer(args.common_tokenizer), load_tokenizer(args.model_tokenizer)
    encode = lambda tok: (lambda text: tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    if args.prompts < 1:
        parser.error("--prompts must be positive")
    rng = random.Random(args.seed)
    mix = policy["prompt_lengths"], policy["prompt_weights"]
    # mixed.input.request_mix: draw the two phase orders successively from the local seeded generator.
    order = request_order(rng, args.prompts, *mix) + request_order(rng, args.prompts, *mix)
    prompts = build_prompts(encode(common), common.decode, args.pool, args.seed, order)
    records = run_load(args.base_url, prompts[:args.prompts], prompts[args.prompts:], policy, args.temperature)
    add_counts(records, lambda t: len(encode(model)(t)), lambda t: len(encode(common)(t)))
    result = dict(seed=args.seed, temperature=args.temperature, policy=policy,
                  thresholds_schema=thresholds.get("schema"), **score(records, policy))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with gzip.open(args.out / "requests.jsonl.gz", "wt") as stream:
        for record in records:
            stream.write(json.dumps({k: v for k, v in record.items() if k != "text"} | dict(text=record["text"][:2000])) + "\n")
    print(json.dumps(dict(seed=args.seed, temperature=args.temperature,
                          verdicts={m: v["passed"] for m, v in result["verdicts"].items()},
                          goodput={m: round(v["goodput"], 2) for m, v in result["verdicts"].items()},
                          visible_share={k: v["visible_share"] for k, v in result["per_length"].items()})))


if __name__ == "__main__":
    main()
