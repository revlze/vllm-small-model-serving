"""Render GSM8K / MMLU-Pro / IFEval requests exactly as lm-eval 0.4.13 builds them.

Runs locally (tools venv with lm-eval 0.4.13 and datasets 4.4.1, HF cache at the pinned
revisions). Output: one JSONL row per (doc, variant) with the chat messages (or raw prompt)
and the generation kwargs lm-eval would send. Targets are attached later by build_data.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import datasets

REVISIONS = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
}
MMLU_SUBJECTS = ["biology", "business", "chemistry", "computer_science", "economics", "engineering",
                 "health", "history", "law", "math", "other", "philosophy", "physics", "psychology"]

# (variant, apply_chat_template, fewshot_as_multiturn, num_fewshot or None for task default, fewshot seed)
VARIANTS = {
    "gsm8k": [("chat-mt-5", True, True, None, 1234), ("chat-mt-5s7", True, True, None, 7),
              ("chat-st-5", True, False, None, 1234), ("chat-0", True, True, 0, 1234),
              ("raw-5", False, False, None, 1234)],
    "mmlu_pro": [("chat-mt-5", True, True, None, 1234), ("chat-st-5", True, False, None, 1234),
                 ("chat-0", True, True, 0, 1234), ("raw-5", False, False, None, 1234)],
    "ifeval": [("chat-0", True, True, None, 1234), ("raw-0", False, False, None, 1234)],
}


def pin_dataset_revisions():
    original = datasets.load_dataset

    def load_dataset(path, *args, **kwargs):
        if path in REVISIONS:
            kwargs["revision"] = REVISIONS[path]
        return original(path, *args, **kwargs)

    datasets.load_dataset = load_dataset
    import lm_eval.api.task as task_module
    task_module.datasets.load_dataset = load_dataset


def json_chat(messages, add_generation_prompt=True):
    # Same representation as lm_eval.models.api_models.TemplateAPI.apply_chat_template for chat APIs.
    from lm_eval.models.api_models import JsonChatStr
    return JsonChatStr(json.dumps(messages, ensure_ascii=False))


def doc_key(suite, doc):
    if suite == "gsm8k":
        text = doc["question"]
    elif suite == "mmlu_pro":
        return f"mmlu_pro/{doc['question_id']}"
    else:
        return f"ifeval/{doc['key']}"
    return "gsm8k/" + hashlib.sha256(text.encode()).hexdigest()[:16]


def render(task_name, suite, variant, chat, multiturn, shots, seed):
    from lm_eval.tasks import TaskManager, get_task_dict
    task = get_task_dict([task_name], TaskManager())[task_name]
    if shots is not None:
        task.set_config(key="num_fewshot", value=shots)
    task.set_fewshot_seed(seed=seed)
    task.build_all_requests(apply_chat_template=chat, fewshot_as_multiturn=multiturn,
                            chat_template=json_chat if chat else None, cache_requests=False)
    rows = []
    for inst in task.instances:
        context, gen_kwargs = inst.args
        row = dict(suite=suite, task=task_name, variant=variant, key=doc_key(suite, inst.doc),
                   doc_id=inst.doc_id, gen_kwargs={k: v for k, v in gen_kwargs.items()})
        doc = inst.doc
        if suite == "gsm8k":
            row["gold"] = doc["answer"]
        elif suite == "mmlu_pro":
            row["gold"] = doc["answer"]
            row["category"] = doc["category"]
        else:
            row["doc"] = dict(key=doc["key"], prompt=doc["prompt"], instruction_id_list=doc["instruction_id_list"],
                              kwargs=doc["kwargs"])
        if chat:
            row["messages"] = json.loads(getattr(context, "prompt", context))
        else:
            row["prompt"] = context
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    pin_dataset_revisions()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w") as stream:
        for suite, variants in VARIANTS.items():
            if args.only and suite != args.only:
                continue
            names = [f"mmlu_pro_{s}" for s in MMLU_SUBJECTS] if suite == "mmlu_pro" else [suite]
            for variant, chat, multiturn, shots, seed in variants:
                for name in names:
                    for row in render(name, suite, variant, chat, multiturn, shots, seed):
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count += 1
                print(suite, variant, "rendered", file=sys.stderr, flush=True)
    print(json.dumps(dict(rows=count, out=str(out))))


if __name__ == "__main__":
    main()
