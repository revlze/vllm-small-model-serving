"""GuideLLM 0.7.4 with terminal-only request-count warmup and actual usage."""
from __future__ import annotations

import importlib.metadata
import inspect
import json
import runpy


def guarded_transition(original, phase, info, state, period):
    active, boundary = original(phase, info, state, period)
    _, requests = phase.compute_limits(max_requests=state.progress.total_requests,
        max_seconds=state.progress.total_duration)
    if period == "start" and requests is not None and info.status not in {"completed", "errored", "cancelled"}:
        return active, None
    return active, boundary


def install_patches():
    if importlib.metadata.version("guidellm") != "0.7.4":
        raise ValueError("This measurement driver requires the frozen GuideLLM 0.7.4")
    from guidellm.benchmark.schemas import base
    from guidellm.schemas import GenerationResponse
    phase = next(cls for cls in vars(base).values()
        if isinstance(cls, type) and "compute_transition_time" in vars(cls))
    transition = phase.compute_transition_time

    def compute_transition_time(self, info, state, period):
        return guarded_transition(transition, self, info, state, period)

    compile_stats = GenerationResponse.compile_stats

    def actual_usage(self, request, info, prefer_response=True):
        if info.status == "completed" and type(self.output_metrics.text_tokens) is not int:
            raise ValueError("Actual server completion-token usage missing; requested output cap is not a measurement")
        return compile_stats(self, request=request, info=info, prefer_response=prefer_response)

    phase.compute_transition_time = compute_transition_time
    GenerationResponse.compile_stats = actual_usage
    import hashlib
    receipt = dict(driver="student-guidellm074-terminal-warmup-actual-usage-v1", guidellm="0.7.4",
        upstream_phase=phase.__name__, upstream_transition_sha256=hashlib.sha256(inspect.getsource(transition).encode()).hexdigest(),
        scope="Student implementation of publicly described terminal-only warmup correction; protected judge runner bytes are unavailable")
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    install_patches()
    runpy.run_module("guidellm", run_name="__main__")
