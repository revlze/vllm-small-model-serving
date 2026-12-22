"""Build the shipped training data from lm-eval-rendered prompts (render_prompts.py output).

Targets: GSM8K '#### N' (raw: ' #### N'), MMLU-Pro 'The answer is (X).' (raw: leading space).
IFEval targets are produced on the pod by the teacher and the official strict checker.
General prompts: first user turns from pinned smoltalk test splits (self-distilled on the pod).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

SMOLTALK_REVISION = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"


def gsm8k_final(gold):
    final = gold.split("####")[-1].strip()
    if not final:
        raise ValueError("empty GSM8K final answer")
    return final


def target_for(row):
    raw = row["variant"].startswith("raw")
    if row["suite"] == "gsm8k":
        text = "#### " + gsm8k_final(row["gold"])
    elif row["suite"] == "mmlu_pro":
        if row["gold"] not in "ABCDEFGHIJ" or len(row["gold"]) != 1:
            raise ValueError(f"bad MMLU-Pro gold {row['gold']!r}")
        text = f"The answer is ({row['gold']})."
    else:
        return None
    return " " + text if raw else text


def general_prompts(paths, count, seed):
    import pyarrow.parquet as pq
    prompts, seen = [], set()
    for path in paths:
        table = pq.read_table(path, columns=["messages"])
        for messages in table.column("messages").to_pylist():
            first = messages[0]
            text = first["content"].strip()
            if first["role"] != "user" or not 20 <= len(text) <= 600 or text in seen:
                continue
            seen.add(text)
            prompts.append(dict(source=Path(path).name, prompt=text))
    random.Random(seed).shuffle(prompts)
    return prompts[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", required=True)
    parser.add_argument("--smoltalk", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--general-count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with open(args.render) as source, gzip.open(out / "bench.jsonl.gz", "wt", compresslevel=9) as sink:
        for line in source:
            row = json.loads(line)
            row["target"] = target_for(row)
            row.pop("gold", None)
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            key = f"{row['suite']}/{row['variant']}"
            counts[key] = counts.get(key, 0) + 1
    prompts = general_prompts(args.smoltalk, args.general_count, args.seed)
    (out / "general_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=0) + "\n")
    manifest = dict(counts=counts, general_prompts=len(prompts), smoltalk_revision=SMOLTALK_REVISION,
                    smoltalk_files=[Path(p).name for p in args.smoltalk],
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (out / "bench.jsonl.gz", out / "general_prompts.json")})
    (out / "data-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
