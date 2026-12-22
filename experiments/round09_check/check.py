"""Round 10 pre-check of the submission on the target GPU with the judge's method.

Standard library only (pod system python3). Runs the submission exactly as the judge does
(prepare.sh, then serve.sh), then:
  1. smoke_submission.py;
  2. mixed_load.py (tools venv) for every (public seed, temperature) in config.json;
  3. lm-eval 0.4.13 per task (GSM8K, IFEval, MMLU-Pro) on subsets of the judge's sizes with the judge's command;
     gates from round-10-thresholds.json.
Every stage writes a receipt; re-running START.sh skips completed stages.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import screen  # noqa: E402  (fit_round07 helpers: hardware, uv bootstrap pieces, process control)

log = screen.log
write_json, read_json = screen.write_json, screen.read_json


def load_config(path=HERE / "config.json"):
    config = read_json(path)
    if config.get("schema") != "llmsm-round09-check-v1":
        raise ValueError("Unknown config schema")
    thresholds = read_json(HERE / config["thresholds"])
    if thresholds.get("schema") != config["thresholds_schema"]:
        raise ValueError(f"thresholds schema {thresholds.get('schema')} != {config['thresholds_schema']}")
    return config, thresholds


# ---------------------------------------------------------------- environments

def ensure_uv(config, cache, output, env):
    version = config["runtime"]["uv"]
    uv = shutil.which("uv")
    current = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.split() if uv else []
    if current[:2] == ["uv", version]:
        return Path(uv)
    bootstrap = cache / "uv-bootstrap"
    if not (bootstrap / "bin/uv").exists():
        screen.run_logged([sys.executable, "-m", "venv", str(bootstrap)], output / "install.log", env)
        screen.run_logged([str(bootstrap / "bin/python"), "-m", "pip", "install", "--disable-pip-version-check",
                           "uv==" + version], output / "install.log", env)
    return bootstrap / "bin/uv"


def tools_python(config, uv, cache, output, env):
    location = cache / "venv-tools"
    screen.run_logged([str(uv), "sync", "--project", str(HERE / "runtime/tools"), "--python",
                       config["runtime"]["python"], "--frozen"], output / "install.log",
                      dict(env, UV_PROJECT_ENVIRONMENT=str(location)))
    return location / "bin/python"


def submission_env(env, uv, cache):
    return dict(env, PATH=f"{uv.parent}:{env.get('PATH', '')}",
                UV_PROJECT_ENVIRONMENT=str(cache / "venv-submission"))


# ---------------------------------------------------------------- stages

class Server:
    """bash serve.sh from the submission copy, as the judge starts it."""

    def __init__(self, env, logfile, port, name, timeout_s):
        self.env, self.logfile, self.port, self.name, self.timeout_s = env, logfile, port, name, timeout_s

    def __enter__(self):
        screen.port_free(self.port)
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.logfile.open("a")
        self.process = subprocess.Popen(["bash", str(HERE / "submission/serve.sh")], cwd=HERE / "submission",
                                        env=self.env, stdout=self.stream, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        started = time.monotonic()
        try:
            screen.wait_ready(self.process, self.port, self.timeout_s, self.name)
        except Exception:
            self.__exit__(None, None, None)
            raise
        self.startup_s = round(time.monotonic() - started, 1)
        return self

    def __exit__(self, *exc):
        screen.stop_group(self.process)
        self.stream.close()


def snapshot_path(env):
    serve = (HERE / "submission/serve.sh").read_text()
    values = dict(line.split("=", 1) for line in serve.splitlines() if line.startswith(("MODEL_KEY=", "MODEL_REVISION=")))
    path = Path(env["HF_HOME"]) / "hub" / values["MODEL_KEY"] / "snapshots" / values["MODEL_REVISION"]
    if not path.is_dir():
        raise RuntimeError(f"prepare.sh did not leave the snapshot at {path}")
    return path


def mixed(config, thresholds, python, env, output, snapshot):
    results = {}
    for seed in config["seeds"]:
        for temperature in config["temperatures"]:
            name = f"seed{seed}-t{temperature:g}"
            target = output / "mixed" / name
            if not (target / "summary.json").exists():
                log(f"mixed load {name}")
                screen.run_logged([str(python), str(HERE / "mixed_load.py"), "--thresholds", str(HERE / config["thresholds"]),
                                   "--pool", str(HERE / config["pool"]), "--common-tokenizer", str(HERE / config["common_tokenizer"]),
                                   "--model-tokenizer", str(snapshot), "--seed", str(seed), "--temperature", str(temperature),
                                   "--out", str(target)], output / "mixed" / f"{name}.log", env, timeout=900)
            summary = read_json(target / "summary.json")
            results[name] = {m: dict(passed=v["passed"], goodput=round(v["goodput"], 2),
                                     failed=[k for k, ok in v["checks"].items() if not ok])
                             for m, v in summary["verdicts"].items()}
            log(f"  {name}: " + json.dumps(results[name]))
    return results


def subsets(settings):
    """Repeatable subsets of the judge's sizes, indices sorted as the judge does. The judge's own indices come
    from a private round seed, so these are a different sample of the same size."""
    picked = {}
    for task, spec in settings["tasks"].items():
        # quality.local_draw: use one RNG per task. The MMLU-Pro pick keys are in published subject order.
        rng = random.Random(f"{settings['subset_seed']}:{task}")
        picked[task] = {name: sorted(rng.sample(range(pool), size)) for name, (pool, size) in spec["pick"].items()}
    return picked


def lmeval_command(python, settings, task, spec, samples, target):
    """The judge's lm-eval 0.4.13 command for one task, run through the revision-pinning wrapper."""
    base_url = "http://127.0.0.1:8000/v1/chat/completions"
    return [str(python), str(HERE / "tools/run_lmeval.py"), "run", "--model", "local-chat-completions",
            "--model_args", f"model=submission,base_url={base_url},num_concurrent={settings['num_concurrent']},"
                            "max_retries=3,tokenized_requests=False,tokenizer_backend=None",
            "--tasks", task, "--samples", str(samples), "--apply_chat_template", "--fewshot_as_multiturn",
            "--output_path", str(target), "--seed", "1234", "--log_samples", *spec["args"]]


def lm_eval(config, thresholds, python, env, output):
    settings = config["lm_eval"]
    picked = subsets(settings)
    scores = {}
    for task, spec in settings["tasks"].items():
        target = output / "lmeval" / task
        done = target / "done.json"
        if not done.exists():
            log(f"lm-eval {task}")
            started = time.monotonic()
            target.mkdir(parents=True, exist_ok=True)
            samples = target / "samples.json"
            write_json(samples, picked[task])
            screen.run_logged(lmeval_command(python, settings, task, spec, samples, target),
                              output / "lmeval" / f"{task}.log", dict(env, NLTK_DATA=str(HERE / "nltk_data")),
                              timeout=2 * 3600)
            results = sorted(target.rglob("results_*.json"))
            if not results:
                raise RuntimeError(f"no lm-eval results in {target}")
            write_json(done, dict(value=read_json(results[-1])["results"][task][spec["metric"]], metric=spec["metric"],
                                  items=sum(map(len, picked[task].values())),
                                  seconds=round(time.monotonic() - started, 1)))
        result = read_json(done)
        result["gate"] = thresholds["quality_gates"][task]
        result["passed"] = result["value"] >= result["gate"]
        scores[task] = result
        log(f"  {task}: " + json.dumps(result))
    scores["passed"] = all(scores[task]["passed"] for task in settings["tasks"])
    return scores


def pack(output):
    archive = output.parent / (output.name + ".tar.gz")
    temporary = archive.with_suffix(".gz.tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        tar.add(output, arcname=output.name)
    temporary.replace(archive)
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=HERE / "results")
    default_cache = Path("/workspace") if Path("/workspace").is_dir() else Path.home() / ".cache"
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("SPEED_SCREEN_CACHE", default_cache / "speed-screen-cache")))
    parser.add_argument("--skip-lmeval", action="store_true")
    args = parser.parse_args(argv)
    config, thresholds = load_config()
    output, cache = args.output.resolve(), args.cache.resolve()
    output.mkdir(parents=True, exist_ok=True)
    hardware = screen.hardware()
    write_json(output / "hardware.json", hardware)
    if not hardware.get("target_gpu_match"):
        log(f"WARNING: {hardware.get('gpu')} is not the target GPU: startup and visible-token shares are "
            "meaningful, latency and goodput say nothing about the judge")
    env = screen.base_environment(cache)
    uv = ensure_uv(config, cache, output, env)
    log("tools venv (guidellm/lm-eval/transformers, CPU torch)")
    python = tools_python(config, uv, cache, output, env)
    senv = submission_env(env, uv, cache)
    if not (output / "prepare.done").exists():
        log("bash prepare.sh (judge networked phase)")
        screen.run_logged(["bash", str(HERE / "submission/prepare.sh")], output / "prepare.log", senv, timeout=3600)
        (output / "prepare.done").write_text(screen.utc_now() + "\n")
    snapshot = snapshot_path(senv)
    receipt = dict(started_utc=screen.utc_now(), thresholds_schema=thresholds["schema"])
    log("bash serve.sh")
    with Server(senv, output / "server.log", 8000, "submission", config["startup_timeout_s"]) as server:
        receipt["startup_s"] = server.startup_s
        log(f"  ready in {server.startup_s} s")
        screen.run_logged([sys.executable, str(HERE / "submission/scripts/smoke_submission.py")],
                          output / "smoke.log", env, timeout=300)
        log("  smoke passed")
        receipt["mixed"] = mixed(config, thresholds, python, env, output, snapshot)
        if not args.skip_lmeval:
            receipt["lm_eval"] = lm_eval(config, thresholds, python, env, output)
    server_log = (output / "server.log").read_text(errors="replace")
    receipt["server_log_lines"] = [line for line in server_log.splitlines()
                                   if any(k in line.lower() for k in ("model runner", "logits", "logitsproc"))][:20]
    receipt["finished_utc"] = screen.utc_now()
    write_json(output / "receipt.json", receipt)
    log("SUMMARY " + json.dumps(receipt, indent=1))
    log(f"DONE. Download: {pack(output)}")


if __name__ == "__main__":
    main()
