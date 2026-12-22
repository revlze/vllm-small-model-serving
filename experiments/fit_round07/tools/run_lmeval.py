"""lm-eval 0.4.13 CLI with dataset revisions pinned to the judge's published provenance (tools venv)."""
from __future__ import annotations

import sys

import datasets

REVISIONS = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
}
_original = datasets.load_dataset


def load_dataset(path, *args, **kwargs):
    if path in REVISIONS:
        kwargs["revision"] = REVISIONS[path]
    return _original(path, *args, **kwargs)


datasets.load_dataset = load_dataset
import lm_eval.api.task as task_module  # noqa: E402

task_module.datasets.load_dataset = load_dataset

from lm_eval.__main__ import cli_evaluate  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "lm_eval"
    cli_evaluate()
