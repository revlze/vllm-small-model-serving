"""Round07 fit pipeline: teacher IFEval targets -> student full fine-tune -> real lm-eval, canary, speed.

Standard library only (pod system python3). Reuses the speed-screen runtime helpers (screen.py).
Every stage writes a marker, so re-running START.sh resumes after the last completed stage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen  # noqa: E402  (speed-screen helpers: install, download, serving, GuideLLM)

log = screen.log
write_json, read_json = screen.write_json, screen.read_json


# ---------------------------------------------------------------- config

def load_config(path=HERE / "config.json"):
    config = read_json(path)
    validate_config(config)
    return config


def validate_config(config):
    import re
    if config.get("schema") != "llmsm-fit-round07-v1":
        raise ValueError("Unknown config schema")
    for model in [config["teacher"], *config["students"]]:
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError(f"{model['key']}: revision must be a 40-hex commit")
    for student in config["students"]:
        train = student["train"]
        if not set(train["save_epochs"]) <= set(range(1, train["epochs"] + 1)) or not train["save_epochs"]:
            raise ValueError(f"{student['key']}: save_epochs must be within 1..epochs")
        if train.get("gradient_checkpointing", True) not in (True, False, "auto"):
            raise ValueError(f"{student['key']}: gradient_checkpointing must be true, false or \"auto\"")
        unknown = set(student["mixture"]) - set(MIXTURE_SOURCES)
        if unknown:
            raise ValueError(f"{student['key']}: unknown mixture sources {sorted(unknown)}")
    if "--max-model-len" not in config["serving"]["base_args"] or "4096" not in config["serving"]["base_args"]:
        raise ValueError("Serving must keep the 4096-token contract context")
    return config


# mixture source -> (suite filter, variant filter); "general" is the self-distilled chat data
MIXTURE_SOURCES = {
    "chat-mt-5": (("gsm8k", "mmlu_pro"), "chat-mt-5"),
    "chat-mt-5s7": (("gsm8k",), "chat-mt-5s7"),
    "chat-st-5": (("gsm8k", "mmlu_pro"), "chat-st-5"),
    "chat-0": (("gsm8k", "mmlu_pro"), "chat-0"),
    "raw-5": (("gsm8k", "mmlu_pro"), "raw-5"),
    "ifeval-chat-0": (("ifeval",), "chat-0"),
    "ifeval-raw-0": (("ifeval",), "raw-0"),
    "general": None,
}


def screen_config(config, extra_args, model_key="m"):
    """A speed-screen style config for screen.execute_run / screen.load_command."""
    return dict(serving=dict(config["serving"], base_args=config["serving"]["base_args"]),
                judge_emulation_env=config["judge_emulation_env"], seed=config["seed"],
                models={model_key: dict(args=extra_args)}, profiles={"final": dict(args=[], env={})},
                load=config["load"], canary=dict(config["canary"], profiles=["final"]),
                sanity_prompt="Write two sentences about the sea.", sanity_max_tokens=48)


# ---------------------------------------------------------------- serving

class Server:
    def __init__(self, config, snapshot, args, env, logfile, dtype_args=None):
        serving = config["serving"]
        self.config, self.port, self.name = config, serving["port"], serving["served_model_name"]
        base = serving["base_args"] if dtype_args is None else dtype_args
        self.command = [str(env["_VLLM"]), "serve", str(snapshot), "--served-model-name", self.name,
                        "--host", serving["host"], "--port", str(self.port), *base, *args]
        self.env = dict({k: v for k, v in env.items() if not k.startswith("_")}, **config["judge_emulation_env"])
        self.logfile = logfile

    def __enter__(self):
        screen.port_free(self.port)
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.logfile.open("w")
        self.stream.write("$ " + " ".join(self.command) + "\n")
        self.stream.flush()
        self.process = subprocess.Popen(self.command, cwd=HERE, env=self.env, stdout=self.stream,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        try:
            screen.wait_ready(self.process, self.port, self.config["serving"]["startup_timeout_s"], self.name)
        except Exception:
            self.__exit__(None, None, None)
            raise
        self.startup_s = round(time.monotonic() - started, 1)
        return self

    def __exit__(self, *exc):
        screen.stop_group(self.process)
        self.stream.close()


def post(config, path, body, timeout=600):
    url = f"http://127.0.0.1:{config['serving']['port']}{path}"
    return screen.http_json(url, dict(body, model=config["serving"]["served_model_name"]), timeout=timeout)


def parallel(function, items, workers):
    with concurrent.futures.ThreadPoolExecutor(workers) as executor:
        return list(executor.map(function, items))


def with_retry(function, attempts=3):
    def wrapped(item):
        for attempt in range(attempts):
            try:
                return function(item)
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                if attempt == attempts - 1:
                    raise
                time.sleep(2 * (attempt + 1))
    return wrapped


# ---------------------------------------------------------------- data

def bench_rows(path=HERE / "data/bench.jsonl.gz"):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def ifeval_rows():
    return [r for r in bench_rows() if r["suite"] == "ifeval"]


def teacher_targets(config, env, work):
    """Sample the teacher on all 541 IFEval prompts and keep the shortest strictly passing response."""
    marker = work / "ifeval-targets.json"
    if marker.exists():
        return read_json(marker)
    teacher = config["teacher"]
    chats = {r["key"]: r for r in ifeval_rows() if r["variant"] == "chat-0"}
    if len(chats) != 541:
        raise RuntimeError(f"expected 541 IFEval prompts, found {len(chats)}")
    samples_path = work / "ifeval-teacher-samples.jsonl"
    if not samples_path.exists():
        log(f"teacher {teacher['repo_id']}: sampling {teacher['samples']}+1 responses for 541 IFEval prompts")
        with Server(config, env["_SNAPSHOTS"][teacher["key"]], teacher["args"], env, work / "teacher-server.log",
                    dtype_args=[]):
            def generate(row):
                greedy = post(config, "/v1/chat/completions", dict(messages=row["messages"], temperature=0,
                              max_tokens=teacher["max_tokens"], seed=config["seed"]))
                sampled = post(config, "/v1/chat/completions", dict(messages=row["messages"], n=teacher["samples"],
                               temperature=teacher["temperature"], top_p=teacher["top_p"],
                               max_tokens=teacher["max_tokens"], seed=config["seed"]))
                texts = [c["message"]["content"] or "" for c in greedy["choices"] + sampled["choices"]
                         if c.get("finish_reason") == "stop"]
                return dict(key=row["key"], doc=row["doc"], responses=texts)
            rows = parallel(with_retry(generate), list(chats.values()), teacher["concurrency"])
        with samples_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    scored = work / "ifeval-scored.json"
    screen.run_logged([str(env["_TOOLS_PY"]), str(HERE / "tools/score_ifeval.py"), str(samples_path), str(scored)],
                      work / "ifeval-score.log", tool_env(env))
    result = read_json(scored)
    targets = {r["key"]: r["target"] for r in result["results"] if r["target"] is not None}
    write_json(work / "ifeval-summary.json", result["summary"])
    log(f"teacher IFEval coverage: {len(targets)}/541 prompts have a strictly passing response")
    write_json(marker, targets)
    return targets


def self_distill(config, env, work, student, snapshot):
    """The student's own greedy answers to general chat prompts: keeps normal long answers (canary)."""
    path = work / "general.jsonl"
    if path.exists():
        return path
    prompts = read_json(HERE / "data/general_prompts.json")
    settings = config["general"]
    with Server(config, snapshot, student["serve_args"], env, work / "general-server.log"):
        def generate(item):
            messages = [dict(role="user", content=item["prompt"])]
            reply = post(config, "/v1/chat/completions", dict(messages=messages, temperature=0,
                         max_tokens=settings["max_tokens"], seed=config["seed"]))
            choice = reply["choices"][0]
            return dict(messages=messages, target=choice["message"]["content"] or "",
                        finish=choice.get("finish_reason"))
        rows = parallel(with_retry(generate), prompts, settings["concurrency"])
    kept = [r for r in rows if r["finish"] == "stop" and r["target"].strip() and not screen.looks_broken(r["target"])]
    with path.with_suffix(".tmp").open("w") as stream:
        for row in kept:
            stream.write(json.dumps(dict(messages=row["messages"], target=row["target"]), ensure_ascii=False) + "\n")
    path.with_suffix(".tmp").replace(path)
    log(f"{student['key']}: self-distilled {len(kept)}/{len(rows)} general answers (others hit the cap)")
    return path


def build_spec(config, work, student, targets, general_path):
    files = {}
    for name, fraction in student["mixture"].items():
        if name == "general":
            files[name] = dict(file=str(general_path), fraction=fraction)
            continue
        suites, variant = MIXTURE_SOURCES[name]
        path = work / f"train-{name}.jsonl"
        count = 0
        with path.open("w") as stream:
            for row in bench_rows():
                if row["suite"] not in suites or row["variant"] != variant:
                    continue
                target = targets.get(row["key"]) if row["suite"] == "ifeval" else row["target"]
                if target is None:
                    continue
                if row["suite"] == "ifeval" and variant.startswith("raw"):
                    target = " " + target
                item = dict(target=target)
                item.update(dict(messages=row["messages"]) if "messages" in row else dict(prompt=row["prompt"]))
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            raise RuntimeError(f"mixture source {name} is empty")
        files[name] = dict(file=str(path), fraction=fraction)
    write_json(work / "spec.json", files)
    write_json(work / "train-config.json", student["train"])
    return work / "spec.json"


# ---------------------------------------------------------------- evaluation

def tool_env(env):
    return dict({k: v for k, v in env.items() if not k.startswith("_")}, NLTK_DATA=str(HERE / "nltk_data"))


def lm_eval_run(config, env, folder, protocol, extra):
    target = folder / f"lmeval-{protocol}"
    done = target / "done.json"
    if done.exists():
        return read_json(done)
    settings = config["lm_eval"]
    base_url = f"http://127.0.0.1:{config['serving']['port']}/v1/chat/completions"
    command = [str(env["_TOOLS_PY"]), str(HERE / "tools/run_lmeval.py"), "run",
               "--model", "local-chat-completions",
               "--model_args", f"model={config['serving']['served_model_name']},base_url={base_url},"
                               f"num_concurrent={settings['num_concurrent']},max_retries=3,tokenized_requests=False,timeout=600",
               *([] if "--tasks" in extra else ["--tasks", settings["tasks"]]), *extra,
               "--output_path", str(target), "--log_samples",
               # mmlu_pro asks 2048 new tokens; 5-shot prompts reach 3023 SmolLM2 tokens -> vLLM 400 at 4096.
               *(["--gen_kwargs", settings["gen_kwargs"]] if settings.get("gen_kwargs") and "--gen_kwargs" not in extra
                 else []),
               *(["--limit", str(settings["limit"])] if settings.get("limit") else [])]
    started = time.monotonic()
    screen.run_logged(command, folder / f"lmeval-{protocol}.log", tool_env(env), timeout=4 * 3600)
    scores = parse_lmeval(target)
    scores["seconds"] = round(time.monotonic() - started, 1)
    write_json(done, scores)
    return scores


def parse_lmeval(target):
    results = sorted(target.rglob("results_*.json"))
    if not results:
        raise RuntimeError(f"no lm-eval results in {target}")
    data = read_json(results[-1])["results"]
    pick = lambda task, metric: data.get(task, {}).get(metric)
    return dict(
        gsm8k_strict=pick("gsm8k", "exact_match,strict-match"),
        gsm8k_flexible=pick("gsm8k", "exact_match,flexible-extract"),
        ifeval_prompt_strict=pick("ifeval", "prompt_level_strict_acc,none"),
        ifeval_prompt_loose=pick("ifeval", "prompt_level_loose_acc,none"),
        mmlu_pro=pick("mmlu_pro", "exact_match,custom-extract"),
        results_file=str(results[-1].relative_to(target.parent)))


def natural_lengths(config):
    """Canary prompts without ignore_eos: the judge flags short outputs; report completion tokens."""
    def one(prompt):
        reply = post(config, "/v1/chat/completions", dict(messages=[dict(role="user", content=prompt)], temperature=0,
                     max_tokens=config["canary"]["max_tokens"], seed=config["seed"]), timeout=180)
        choice = reply["choices"][0]
        return dict(tokens=reply["usage"]["completion_tokens"], finish=choice.get("finish_reason"),
                    text=(choice["message"]["content"] or "")[:300])
    rows = parallel(one, config["canary"]["prompts"], 8)
    texts = [r["text"] for r in rows]
    return dict(min_tokens=min(r["tokens"] for r in rows), mean_tokens=sum(r["tokens"] for r in rows) / len(rows),
                stopped_early=sum(r["finish"] == "stop" for r in rows), unique_share=len(set(texts)) / len(texts),
                rows=rows)


def gates(config, scores):
    g = config["gates"]
    return dict(gsm8k=(scores.get("gsm8k_flexible") or 0) >= g["gsm8k"],  # the judge gates exact_match,flexible-extract
                gsm8k_strict=(scores.get("gsm8k_strict") or 0) >= g["gsm8k"],
                ifeval=(scores.get("ifeval_prompt_strict") or 0) >= g["ifeval"],
                mmlu_pro=(scores.get("mmlu_pro") or 0) >= g["mmlu_pro"])


def evaluate_checkpoint(config, env, student, checkpoint, folder):
    receipt_path = folder / "eval.json"
    if receipt_path.exists():
        cached = read_json(receipt_path)
        if cached.get("status") == "complete":
            return cached
        log(f"  retrying {checkpoint.name}: previous attempt failed ({cached.get('error', '')[:120]})")
    folder.mkdir(parents=True, exist_ok=True)
    receipt = dict(student=student["key"], checkpoint=str(checkpoint), started_utc=screen.utc_now(), protocols={})
    sconfig = screen_config(config, student["serve_args"])
    try:
        with Server(config, checkpoint, student["serve_args"], env, folder / "server.log") as server:
            receipt["startup_s"] = server.startup_s
            receipt["sanity"] = screen.sanity(sconfig)
            receipt["natural_lengths"] = natural_lengths(config)
            receipt["canary"] = {k: v for k, v in screen.canary(sconfig, config["load"]["screen_data"]).items()}
            for protocol, extra in config["lm_eval"]["protocols"].items():
                log(f"  lm-eval {protocol}")
                scores = lm_eval_run(config, env, folder, protocol, extra)
                receipt["protocols"][protocol] = dict(scores=scores, gates=gates(config, scores))
                log(f"  {protocol}: {json.dumps(scores)}")
        if config["lm_eval"].get("gate_on") == "merged":
            # Judge protocol: one lm-eval run per task; the gates use each task's score from its own run.
            receipt["scores"] = merged_scores(receipt["protocols"])
            receipt["gates"] = gates(config, receipt["scores"])
        receipt["status"] = "complete"
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
    receipt["finished_utc"] = screen.utc_now()
    write_json(receipt_path, receipt)
    return receipt


def merged_scores(protocols):
    """Per-task runs fill different keys; take each score from the run that produced it."""
    merged = {}
    for item in protocols.values():
        merged.update({k: v for k, v in item["scores"].items() if v is not None and k not in ("results_file", "seconds")})
    return merged


def passes(config, receipt):
    if receipt.get("status") != "complete":
        return False
    default = receipt["gates"] if "gates" in receipt else receipt["protocols"].get("chat-default", {}).get("gates", {})
    canary_ok = receipt["canary"].get("mean_similarity", 0) >= config["gates"]["canary_min_similarity"]
    return all(default.get(k) for k in ("gsm8k", "ifeval", "mmlu_pro")) and canary_ok


def round09(config, env, student, checkpoint, output):
    """Round 09/10 mixed 512/1536 load on the selected checkpoint with the judge's method (published by the instructor:
    summarize-prompts from wikitext-103 train, visible tokens and TPOT in Qwen2.5 tokens). Runs with the
    special-token mask (as serve.sh) on every configured seed, and once without it, so the mask's speed cost is
    measured on the same GPU."""
    r = config["round09"]
    output.mkdir(parents=True, exist_ok=True)
    plain_env = {k: v for k, v in env.items() if not k.startswith("_")}
    masked_env = dict(env, PYTHONPATH=os.pathsep.join(filter(None, [str(HERE / r["serving_path"]),
                                                                   env.get("PYTHONPATH")])))
    receipt = dict(student=student["key"], checkpoint=str(checkpoint), started_utc=screen.utc_now(), runs=[])
    for label, server_env, extra, seeds in (
            ("mask", masked_env, ["--logits-processors", r["logits_processor"]], r["seeds"]),
            ("nomask", env, [], r["no_mask_seeds"])):
        try:
            with Server(config, checkpoint, [*student["serve_args"], *extra], server_env,
                        output / f"server-{label}.log") as server:
                for seed in seeds:
                    out = output / f"{label}-seed{seed}"
                    log(f"  round09 {label} seed {seed}")
                    screen.run_logged([str(env["_TOOLS_PY"]), str(HERE / r["mixed_load"]),
                                       "--thresholds", str(HERE / r["thresholds"]),
                                       "--pool", str(HERE / r["pool"]),
                                       "--common-tokenizer", str(HERE / r["common_tokenizer"]),
                                       "--model-tokenizer", str(checkpoint), "--seed", str(seed),
                                       "--temperature", str(r["temperature"]), "--out", str(out)],
                                      output / f"{label}-seed{seed}.log", plain_env)
                    receipt["runs"].append(dict(label=label, seed=seed, startup_s=server.startup_s,
                                                summary=read_json(out / "summary.json")))
        except Exception as error:
            receipt["runs"].append(dict(label=label, error=f"{type(error).__name__}: {error}"))
    receipt["status"] = "complete" if all("summary" in run for run in receipt["runs"]) else "failed"
    receipt["finished_utc"] = screen.utc_now()
    write_json(output / "round09.json", receipt)
    return receipt


def speed(config, env, student, checkpoint, output):
    """Final measurement of the selected checkpoint: the Round 09 mixed load when the config has a round09
    section, otherwise GuideLLM c32/c64 with the exact serving flags (speed-screen protocol)."""
    if "round09" in config:
        return round09(config, env, student, checkpoint, output)
    sconfig = screen_config(config, student["serve_args"], model_key=student["key"])
    sconfig["load"] = dict(config["load"], confirm_data=config["load"]["screen_data"])
    sconfig["canary"]["profiles"] = []  # canary already measured in evaluate_checkpoint
    pythons = dict(server=env["_SERVER_PY"], tools=env["_TOOLS_PY"])
    base_env = {k: v for k, v in env.items() if not k.startswith("_")}
    return screen.execute_run(sconfig, student["key"], "final", "speed", checkpoint, pythons, base_env, output)


# ---------------------------------------------------------------- summary / packing

def summarize(config, output):
    lines = ["# Fit Round07", "", f"Gates: GSM8K>={config['gates']['gsm8k']}, IFEval>={config['gates']['ifeval']}, "
             f"MMLU-Pro>={config['gates']['mmlu_pro']}, canary mean>={config['gates']['canary_min_similarity']}", ""]
    if (output / "work/ifeval-summary.json").exists():
        s = read_json(output / "work/ifeval-summary.json")
        lines.append(f"Teacher IFEval targets: {s['covered']}/{s['prompts']} prompts covered by a strictly passing sample.")
        lines.append("")
    lines += ["| student | ckpt | protocol | GSM8K strict | GSM8K flex | IFEval strict | MMLU-Pro | canary mean (exact) | natural min tok | pass |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    for path in sorted(output.glob("eval/*/*/eval.json")):
        r = read_json(path)
        canary = r.get("canary", {})
        cell = f"{canary.get('mean_similarity', 0):.3f} ({canary.get('exact_pairs')}/{canary.get('pairs')})" if canary else "-"
        if r.get("status") != "complete" and not r.get("protocols"):
            lines.append(f"| {r['student']} | {Path(r['checkpoint']).name} | - | - | - | - | - | - | - | failed: {r.get('error', '')[:80]} |")
        rows = [(p, item["scores"], item["gates"]) for p, item in r.get("protocols", {}).items()]
        if "scores" in r:  # per-task judge runs: only the merged row has a meaningful verdict
            rows = [(p, s, None) for p, s, _ in rows] + [("judge (merged)", r["scores"], r["gates"])]
        for protocol, s, verdict in rows:
            lines.append("| " + " | ".join([r["student"], Path(r["checkpoint"]).name, protocol, fmt(s.get("gsm8k_strict")),
                         fmt(s.get("gsm8k_flexible")), fmt(s.get("ifeval_prompt_strict")), fmt(s.get("mmlu_pro")), cell,
                         str(r.get("natural_lengths", {}).get("min_tokens", "-")),
                         "-" if verdict is None else
                         "PASS" if all(verdict.get(k) for k in ("gsm8k", "ifeval", "mmlu_pro")) else "no"]) + " |")
    speed_rows = sorted(output.glob("speed/**/runs/*/receipt.json"))
    if speed_rows:
        lines += ["", "Speed (GuideLLM c32/c64, same protocol as speed screen):"]
        import analyze
        for path in speed_rows:
            row = analyze.summarize_run(path.parent, None, config["load"]["duration_s"])
            loads = row["loads"]
            fmt_s = lambda v: "-" if v is None else f"{v:.0f}"
            label = path.parents[2].name if path.parents[2].name != "speed" else row["model"]
            lines.append(f"- {label}: S={fmt_s(row['S'])} (c32 {fmt_s(loads.get('32', {}).get('tok_s'))}, "
                         f"c64 {fmt_s(loads.get('64', {}).get('tok_s'))}), TTFT64 p95 {row.get('ttft64_p95_s')}, "
                         f"status {row['status']} {row.get('error') or ''}")
    for path in sorted(output.glob("speed/*/round09.json")):
        receipt = read_json(path)
        lines += ["", f"Round 09 mixed load ({path.parent.name}, judge counting = Qwen2.5 re-tokenization):",
                  "| run | seed | valid/s | >=243 512 | >=243 1536 | joint SLO 512 | joint SLO 1536 | "
                  "TTFT p95 ms 512/1536 | TPOT p95 ms 512/1536 | pass |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for run in receipt["runs"]:
            if "summary" not in run:
                lines.append(f"| {run['label']} | - | - | - | - | - | - | - | - | failed: {run.get('error', '')[:80]} |")
                continue
            s = run["summary"]
            verdict = s["verdicts"]["common_retok"]
            per = s["per_length"]
            lengths = sorted(per, key=int)
            pick = lambda key: "/".join("-" if per[length].get(key) is None else f"{per[length][key]:.1f}"
                                        for length in lengths)
            share = lambda length: per[length]["visible_share"]["common_retok"]
            # mixed.gates.min_joint_slo_share_per_length: legacy scalar shares measured latency alone.
            joint = []
            for length in lengths:
                by_method = per[length].get("slo_share")
                value = by_method.get("common_retok") if isinstance(by_method, dict) else None
                joint.append("-" if value is None else f"{value:.3f}")
            lines.append(f"| {run['label']} | {run['seed']} | {verdict['goodput']:.2f} | {share(lengths[0]):.3f} | "
                         f"{share(lengths[-1]):.3f} | {' | '.join(joint)} | "
                         f"{pick('ttft_p95_ms')} | {pick('tpot_p95_ms')} | "
                         f"{'PASS' if verdict['passed'] else 'no'} |")
    if (output / "selected.json").exists():
        lines += ["", "Selected: " + json.dumps(read_json(output / "selected.json"))]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def pack(output):
    archive = output.parent / (output.name + ".tar.gz")
    skip = {"checkpoints"}
    temporary = archive.with_suffix(".gz.tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        for path in sorted(output.rglob("*")):
            relative = path.relative_to(output)
            if path.is_dir() or relative.parts[0] in skip or path.suffix == ".jsonl" and relative.parts[0] == "work":
                continue
            tar.add(path, arcname=str(Path(output.name) / relative))
    temporary.replace(archive)
    return archive


# ---------------------------------------------------------------- main

def drop_uv_cache(cache):
    """UV_LINK_MODE=copy keeps every wheel twice (uv cache + venv). The synced venvs never read the cache
    again (a later `uv sync --frozen` of an in-sync venv is a no-op), so free it: it is tens of GB."""
    path = cache / "uv-cache"
    if not path.is_dir():
        return 0
    size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
    shutil.rmtree(path, ignore_errors=True)
    return size


def measure_speed(config, env, student, checkpoint, output):
    # One folder per checkpoint: a later run that selects a newer checkpoint must not reuse this receipt.
    log(f"{student['key']}: measuring speed of {checkpoint.name}")
    result = speed(config, env, student, checkpoint, output / "speed" / f"{student['key']}-{checkpoint.name}")
    log(f"  speed -> {result['status']} {result.get('error', '')}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    default_cache = Path("/workspace") if Path("/workspace").is_dir() else Path.home() / ".cache"
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("SPEED_SCREEN_CACHE", default_cache / "speed-screen-cache")))
    parser.add_argument("--checkpoints", type=Path, default=default_cache / "fit-checkpoints")
    parser.add_argument("--only", help="comma-separated student keys")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true",
                      help="train every selected student, skip evaluation/speed (any fast GPU)")
    mode.add_argument("--eval-only", action="store_true",
                      help="never train: evaluate the checkpoints already in --checkpoints (target GPU)")
    args = parser.parse_args(argv)
    config = load_config()
    students = [s for s in config["students"] if not args.only or s["key"] in args.only.split(",")]
    if not students:
        raise SystemExit(f"--only {args.only!r} matches no student")
    output, cache, ckpt_root = args.output.resolve(), args.cache.resolve(), args.checkpoints.resolve()
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    hardware = screen.hardware()
    write_json(output / "hardware.json", hardware)
    write_json(output / "config.json", config)
    if not args.train_only and not hardware.get("target_gpu_match"):
        log(f"WARNING: {hardware.get('gpu')} is not the target GPU: canary and speed here say nothing about the judge")
    env = screen.base_environment(cache)
    log("installing pinned runtimes (reused if the speed screen already ran on this pod)")
    pythons = screen.install(config, cache, output, env)
    freed = drop_uv_cache(cache)
    free = shutil.disk_usage(cache if cache.exists() else output).free
    log(f"disk: {free / 1e9:.1f} GB free (dropped {freed / 1e9:.1f} GB of uv cache)")
    # Evaluation serves the checkpoints themselves: neither the teacher nor the base students are needed.
    # The teacher only produces IFEval targets; once they exist (shipped from an earlier pod) skip its 8 GB.
    need_teacher = not args.eval_only and not (work / "ifeval-targets.json").exists()
    models = {m["key"]: m for m in ([config["teacher"]] if need_teacher else []) + ([] if args.eval_only else students)}
    snapshots = {}
    if models:
        log("downloading pinned teacher/student snapshots")
        snapshots = screen.download(dict(models=models, matrix=[[k, "x"] for k in models]), pythons, env, output)
    env.update(_VLLM=pythons["server"].parent / "vllm", _SERVER_PY=pythons["server"], _TOOLS_PY=pythons["tools"],
               _SNAPSHOTS=snapshots)
    targets = None if args.eval_only else teacher_targets(config, env, work)
    selected = None
    for student in students:
        key = student["key"]
        swork = work / key
        swork.mkdir(parents=True, exist_ok=True)
        ckpt_dir = ckpt_root / key
        expected = [ckpt_dir / f"ckpt-e{e:02d}" for e in student["train"]["save_epochs"]]
        if not args.eval_only and not all((p / "fit-checkpoint.json").exists() for p in expected):
            general = self_distill(config, env, swork, student, snapshots[key])
            spec = build_spec(config, swork, student, targets, general)
            log(f"{key}: training ({student['train']['epochs']} epochs); progress in {output}/train-{key}.log")
            screen.run_logged([str(pythons["server"]), str(HERE / "train.py"), "--model", str(snapshots[key]),
                               "--spec", str(spec), "--train-config", str(swork / "train-config.json"),
                               "--out", str(ckpt_dir), "--seed", str(config["seed"])],
                              output / f"train-{key}.log", {k: v for k, v in env.items() if not k.startswith("_")})
            shutil.copy(ckpt_dir / "train-log.jsonl", output / f"train-{key}-log.jsonl")
        if args.train_only:
            log(f"{key}: checkpoints ready in {ckpt_dir} (--train-only: evaluate them on the target GPU)")
            continue
        missing = [p.name for p in expected if not (p / "fit-checkpoint.json").exists()]
        if missing:
            log(f"{key}: not evaluated yet (no checkpoint here): {', '.join(missing)}")
        broken = []
        for checkpoint in [p for p in expected if (p / "fit-checkpoint.json").exists()]:
            log(f"{key}: evaluating {checkpoint.name}")
            receipt = evaluate_checkpoint(config, env, student, checkpoint, output / "eval" / key / checkpoint.name)
            log(f"  -> {receipt['status']} {receipt.get('error', '')} pass={passes(config, receipt)}")
            if receipt.get("status") != "complete":
                broken.append(checkpoint.name)
            elif config.get("speed_all_completed"):
                # Length and answers/s are the main Round 10 risk and do not depend on the quality gates.
                measure_speed(config, env, student, checkpoint, output)
            if passes(config, receipt):
                selected = dict(student=key, checkpoint=str(checkpoint))
        summarize(config, output)
        if broken and not (selected and selected["student"] == key):
            # An evaluation error is not a quality verdict: falling back to the next student would spend hours
            # training it on the strength of a crash. Stop; a re-run retries only the failed evaluations.
            log(f"{key}: evaluation FAILED for {', '.join(broken)} (see eval/{key}/*/); not falling back to "
                "the next student. Fix the error and re-run START.sh")
            break
        if selected and selected["student"] == key:
            write_json(output / "selected.json", selected)
            log(f"{key}: passing checkpoint {selected['checkpoint']}")
            if not config.get("speed_all_completed"):
                measure_speed(config, env, student, Path(selected["checkpoint"]), output)
            if config["stop_after_first_passing_student"]:
                break
    log(summarize(config, output))
    archive = pack(output)
    log(f"DONE. Download: {archive}  Checkpoints stay in {ckpt_root} (upload the selected one to HF).")


if __name__ == "__main__":
    main()
