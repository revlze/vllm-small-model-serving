"""Score candidate IFEval responses with the official lm-eval 0.4.13 checker (tools venv).

Input JSONL rows: {key, doc, responses: [str, ...]}. Output JSON: per key the shortest response
that passes prompt-level strict (and loose), plus pass statistics.
"""
from __future__ import annotations

import json
import sys

from lm_eval.tasks.ifeval.utils import process_results


def choose(row):
    passing = []
    for text in row["responses"]:
        if not text or not text.strip():
            continue
        result = process_results(row["doc"], [text])
        if result["prompt_level_strict_acc"] and result["prompt_level_loose_acc"]:
            passing.append(text)
    best = min(passing, key=len) if passing else None
    return dict(key=row["key"], passing=len(passing), candidates=len(row["responses"]), target=best)


def main(source, target):
    rows = [json.loads(line) for line in open(source)]
    results = [choose(row) for row in rows]
    covered = sum(r["target"] is not None for r in results)
    summary = dict(prompts=len(results), covered=covered, coverage=covered / max(1, len(results)),
                   greedy_pass=None)
    json.dump(dict(summary=summary, results=results), open(target, "w"), ensure_ascii=False, indent=0)
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
