"""Round07 speed screen: several small models x vLLM serving profiles on one GPU.

Standard library only; runs with the pod's system python3. Each run (model, profile, phase)
writes one receipt, so an interrupted screen resumes without repeating completed runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
MIN_DRIVER = (580, 126, 20)  # pinned torch 2.13.0+cu130 runtime


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message):
    print(f"[{utc_now()}] {message}", flush=True)


# ---------------------------------------------------------------- configuration

def load_config(path=HERE / "config.json"):
    config = read_json(path)
    validate_config(config)
    return config


def validate_config(config):
    if config.get("schema") != "llmsm-speed-screen-v1":
        raise ValueError("Unknown config schema")
    for key, model in config["models"].items():
        if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError(f"{key}: revision must be an immutable 40-hex commit")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", model["repo_id"]):
            raise ValueError(f"{key}: invalid repo_id")
    seen = set()
    for model, profile in config["matrix"]:
        if model not in config["models"] or profile not in config["profiles"]:
            raise ValueError(f"Matrix entry {model}/{profile} is undefined")
        if set(config["profiles"][profile]) != {"args", "env"}:
            raise ValueError(f"Profile {profile} must have exactly args and env")
        if (model, profile) in seen:
            raise ValueError(f"Duplicate matrix entry {model}/{profile}")
        seen.add((model, profile))
    if sorted(config["load"]["concurrencies"]) != [32, 64]:
        raise ValueError("The judge S uses exactly c32 and c64")
    if config["load"]["output_tokens"] != 256:
        raise ValueError("Judge speed protocol uses 256 output tokens")
    canary_cfg = config.get("canary")
    if canary_cfg is not None:
        if not canary_cfg["prompts"] or any(p not in config["profiles"] for p in canary_cfg["profiles"]):
            raise ValueError("Canary needs prompts and defined profiles")
    if not 0 <= config["confirm_top"] <= len(config["matrix"]):
        raise ValueError("confirm_top out of range")
    for name in ("screen_data", "confirm_data"):
        if not (HERE / config["load"][name]).is_file():
            raise ValueError(f"Missing load data {config['load'][name]}")
    return config


def run_id(model, profile, phase):
    return f"{phase}--{model}--{profile}"


def server_command(vllm, snapshot, config, model_key, profile):
    serving = config["serving"]
    # argparse keeps the last occurrence, so profile args (e.g. --dtype bfloat16) override base args.
    return [str(vllm), "serve", str(snapshot),
            "--served-model-name", serving["served_model_name"],
            "--host", serving["host"], "--port", str(serving["port"]),
            *serving["base_args"], *config["models"][model_key]["args"], *config["profiles"][profile]["args"]]


def server_env(base_env, config, profile):
    return dict(base_env, **config["judge_emulation_env"], **config["profiles"][profile]["env"],
                VLLM_LOGGING_LEVEL="INFO")


def load_command(python, config, concurrency, data, target):
    settings = config["load"]
    serving = config["serving"]
    body = dict(temperature=0, top_p=1, seed=config["seed"], ignore_eos=True,
                stream_options=dict(include_usage=True))
    backend = dict(kind="openai_http", target=f"http://127.0.0.1:{serving['port']}",
                   model=serving["served_model_name"], request_format="/v1/chat/completions",
                   stream=True, timeout=settings["request_timeout_s"], extras={"body": body})
    return [str(python), str(HERE / "load_driver.py"), "run", "--backend", json.dumps(backend),
            "--profile", f"kind=concurrent,streams={concurrency},warmup=0.1,cooldown=0.1",
            "--constraint", f"kind=max_duration,seconds={settings['duration_s']}",
            "--data", json.dumps(dict(kind="json_file", path=str(HERE / data), load_kwargs=dict(split="train"))),
            "--data-loader", "kind=pytorch,num_workers=0,shuffle=false",
            "--metrics", "kind=generative,prefer_response_metrics=true",
            "--seed", f"kind=static,value={config['seed']}",
            "--tokenizer", json.dumps(dict(kind="huggingface_auto", model=str(HERE / "bundle/speed-tokenizer"),
                                           load_kwargs=dict(local_files_only=True))),
            "--output", "kind=json,path=" + str(target)]


# ---------------------------------------------------------------- process / host telemetry

def parse_proc_stat(text):
    """Return (comm, pgid, utime+stime ticks) from /proc/<pid>/stat; comm may contain spaces."""
    right = text.rindex(")")
    comm = text[text.index("(") + 1:right]
    fields = text[right + 2:].split()
    # fields[0]=state, [2]=pgrp, [11]=utime, [12]=stime (stat fields 3,5,14,15)
    return comm, int(fields[2]), int(fields[11]) + int(fields[12])


def process_snapshot(proc=Path("/proc")):
    result = {}
    if not proc.is_dir():  # non-Linux CPU tests
        return result
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm, pgid, ticks = parse_proc_stat((entry / "stat").read_text())
        except (OSError, ValueError, IndexError):
            continue
        result[int(entry.name)] = (comm, pgid, ticks)
    return result


def cpu_delta(before, after, groups, seconds, hz):
    """CPU% (100 = one core) per process group and the busiest processes inside them."""
    summary = {}
    for name, pgid in groups.items():
        if pgid is None:
            continue
        total = 0.0
        top = []
        for pid, (comm, group, ticks) in after.items():
            if group != pgid:
                continue
            previous = before.get(pid)
            used = ticks - previous[2] if previous and previous[1] == group else 0
            percent = 100.0 * used / hz / seconds
            total += percent
            top.append((round(percent, 1), comm, pid))
        top.sort(reverse=True)
        summary[name] = dict(cpu_pct=round(total, 1), top=[dict(pid=p, comm=c, cpu_pct=v) for v, c, p in top[:6]])
    return summary


def gpu_sample():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,clocks.current.sm",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    values = [v.strip() for v in next(csv.reader(io.StringIO(raw)))]
    keys = ("util_pct", "memory_used_mib", "power_w", "sm_clock_mhz")
    return {k: float(v) if re.fullmatch(r"[0-9.]+", v) else None for k, v in zip(keys, values)}


class Sampler(threading.Thread):
    """1 Hz host CPU per process group plus GPU utilisation, tagged with the active phase."""

    def __init__(self, path, groups):
        super().__init__(daemon=True)
        self.path, self.groups, self.phase = path, groups, "startup"
        self.stop_event = threading.Event()
        self.hz = os.sysconf("SC_CLK_TCK")

    def run(self):
        before, started = process_snapshot(), time.monotonic()
        with open(self.path, "a") as stream:
            while not self.stop_event.wait(1):
                after, now = process_snapshot(), time.monotonic()
                sample = dict(utc=utc_now(), phase=self.phase,
                              cpu=cpu_delta(before, after, self.groups, now - started, self.hz))
                try:
                    sample["gpu"] = gpu_sample()
                except Exception as error:  # telemetry must not stop the screen
                    sample["gpu_error"] = str(error)
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                before, started = after, now

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


# ---------------------------------------------------------------- environment

def hardware():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("GPU run requires Linux x86_64")
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                   "--format=csv,noheader,nounits"], text=True, timeout=15)
    rows = list(csv.reader(io.StringIO(raw)))
    if len(rows) != 1:
        raise RuntimeError("Use a single visible GPU")
    name, driver, memory, capability = [s.strip() for s in rows[0]]
    if tuple(int(x) for x in driver.split(".")) < MIN_DRIVER:
        raise RuntimeError(f"Driver {driver} is older than {'.'.join(map(str, MIN_DRIVER))} required by CUDA 13 torch")
    cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), None)
    return dict(gpu=name, driver=driver, memory_total_mib=float(memory), compute_capability=capability,
                target_gpu_match=name == "NVIDIA GeForce RTX 5070 Ti", cpu_model=cpu_model, cpu_count=os.cpu_count(),
                platform=platform.platform(), mem_total=Path("/proc/meminfo").read_text().splitlines()[0],
                captured_utc=utc_now())


def base_environment(cache):
    env = dict(os.environ, HF_HOME=str(cache / "huggingface"), HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", UV_CACHE_DIR=str(cache / "uv-cache"), UV_LINK_MODE="copy",
               UV_HTTP_TIMEOUT="60", UV_HTTP_RETRIES="3", PYTHONUNBUFFERED="1",
               VLLM_CACHE_ROOT=str(cache / "vllm"), TMPDIR=str(cache / "tmp"))
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def run_logged(command, logfile, env, timeout=None):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open("a") as stream:
        stream.write("\n$ " + shlex.join(command) + "\n")
        stream.flush()
        process = subprocess.Popen(command, cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        finally:
            stop_group(process)
    if code:
        raise RuntimeError(f"{command[0]} exited {code}; see {logfile}")


def stop_group(process, grace=30):
    if process.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def install(config, cache, output, env):
    version = config["runtime"]["uv"]
    uv = shutil.which("uv")
    current = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.split() if uv else []
    if current[:2] != ["uv", version]:
        bootstrap = cache / "uv-bootstrap"
        if not (bootstrap / "bin/uv").exists():
            run_logged([sys.executable, "-m", "venv", str(bootstrap)], output / "install.log", env)
            run_logged([str(bootstrap / "bin/python"), "-m", "pip", "install", "--disable-pip-version-check",
                        "uv==" + version], output / "install.log", env)
        uv = str(bootstrap / "bin/uv")
    pythons = {}
    for kind in ("server", "tools"):
        location = cache / ("venv-" + kind)
        run_logged([uv, "sync", "--project", str(HERE / "runtime" / kind), "--python", config["runtime"]["python"],
                    "--frozen"], output / "install.log", dict(env, UV_PROJECT_ENVIRONMENT=str(location)))
        pythons[kind] = location / "bin/python"
    versions = subprocess.check_output([str(pythons["server"]), "-c",
        "import importlib.metadata as m,json,os,vllm;r=os.path.join(os.path.dirname(vllm.__file__),'vllm-rs');"
        "print(json.dumps(dict({p:m.version(p) for p in ('vllm','torch','transformers')},vllm_rs=os.access(r,os.X_OK))))"],
        env=env, text=True, timeout=120)
    write_json(output / "server-versions.json", json.loads(versions))
    return pythons


def download(config, pythons, env, output):
    code = ("import json,sys;from huggingface_hub import snapshot_download as s;"
            "print(s(repo_id=sys.argv[1],revision=sys.argv[2],allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model','*.py']))")
    snapshots = {}
    needed = sorted({m for m, _ in config["matrix"]})
    for key in needed:
        model = config["models"][key]
        for attempt in range(3):
            try:
                path = subprocess.check_output([str(pythons["server"]), "-c", code, model["repo_id"], model["revision"]],
                                               env=env, text=True, timeout=1800).strip().splitlines()[-1]
                break
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(10)
        snapshot = Path(path)
        if snapshot.name != model["revision"]:
            raise RuntimeError(f"{key}: downloaded snapshot {snapshot.name} != pinned revision")
        weights = {p.name: p.stat().st_size for p in sorted(snapshot.glob("*.safetensors"))}
        snapshots[key] = dict(path=str(snapshot), safetensors_bytes=weights)
        log(f"model ready {key}: {sum(weights.values()) / 1e9:.2f} GB")
    write_json(output / "models.json", snapshots)
    return {k: Path(v["path"]) for k, v in snapshots.items()}


# ---------------------------------------------------------------- one run

def http_json(url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; stop that process or pass --port")


def wait_ready(process, port, timeout_s, name):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            models = http_json(f"http://127.0.0.1:{port}/v1/models", timeout=3)
            if any(row.get("id") == name for row in models.get("data", [])):
                return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError("server startup exceeded deadline")


def sanity(config):
    serving = config["serving"]
    body = dict(model=serving["served_model_name"], temperature=0, max_tokens=config["sanity_max_tokens"],
                messages=[dict(role="user", content=config["sanity_prompt"])])
    started = time.monotonic()
    reply = http_json(f"http://127.0.0.1:{serving['port']}/v1/chat/completions", body, timeout=120)
    text = reply["choices"][0]["message"]["content"] or ""
    return dict(text=text, finish_reason=reply["choices"][0].get("finish_reason"),
                completion_tokens=reply.get("usage", {}).get("completion_tokens"),
                seconds=round(time.monotonic() - started, 3), suspicious=looks_broken(text))


def looks_broken(text):
    """Flag FP16 overflow / garbage: empty output or one symbol repeated."""
    stripped = text.strip()
    if not stripped:
        return True
    return len(set(stripped)) <= 2 or bool(re.search(r"(.)\1{15,}", stripped))


def chat(config, prompt, max_tokens, timeout=180):
    serving = config["serving"]
    body = dict(model=serving["served_model_name"], temperature=0, top_p=1, seed=config["seed"],
                max_tokens=max_tokens, ignore_eos=True, messages=[dict(role="user", content=prompt)])
    reply = http_json(f"http://127.0.0.1:{serving['port']}/v1/chat/completions", body, timeout=timeout)
    return reply["choices"][0]["message"]["content"] or ""


def similarity(a, b):
    import difflib
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def canary(config, data, execute=chat):
    """Same greedy prompts idle (sequential) and under background load; returns paired similarity."""
    import concurrent.futures
    settings = config["canary"]
    prompts = settings["prompts"]
    idle = [execute(config, p, settings["max_tokens"]) for p in prompts]
    pool = [json.loads(line)["text"] for line in (HERE / data).read_text().splitlines()[:512]]
    stop = threading.Event()
    counters = dict(done=0, failed=0)
    lock = threading.Lock()

    def background(index):
        position = index
        while not stop.is_set():
            try:
                execute(config, pool[position % len(pool)], settings["max_tokens"])
                key = "done"
            except Exception:
                key = "failed"
            with lock:
                counters[key] += 1
            position += settings["background_streams"]

    threads = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(settings["background_streams"])]
    for thread in threads:
        thread.start()
    time.sleep(3)  # let the background batch fill before the paired requests arrive
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as executor:
        loaded = list(executor.map(lambda p: execute(config, p, settings["max_tokens"]), prompts))
    background_done_during = counters["done"]
    stop.set()
    for thread in threads:
        thread.join(timeout=settings["max_tokens"])
    scores = [similarity(a, b) for a, b in zip(idle, loaded)]
    return dict(mean_similarity=sum(scores) / len(scores), min_similarity=min(scores),
                exact_pairs=sum(a == b for a, b in zip(idle, loaded)), pairs=len(scores), scores=scores,
                background_completed=background_done_during, background_failed=counters["failed"],
                idle=idle, loaded=loaded)


def execute_run(config, model_key, profile, phase, snapshot, pythons, env, output):
    rid = run_id(model_key, profile, phase)
    folder = output / "runs" / rid
    receipt_path = folder / "receipt.json"
    if receipt_path.exists():
        return read_json(receipt_path)
    folder.mkdir(parents=True, exist_ok=True)
    port = config["serving"]["port"]
    port_free(port)
    vllm = pythons["server"].parent / "vllm"
    command = server_command(vllm, snapshot, config, model_key, profile)
    data = config["load"]["confirm_data" if phase == "confirm" else "screen_data"]
    receipt = dict(run=rid, model=model_key, profile=profile, phase=phase, server_argv=command,
                   env=dict(config["judge_emulation_env"], **config["profiles"][profile]["env"]), data=data, started_utc=utc_now(), loads={})
    write_json(folder / "launch.json", receipt)
    started = time.monotonic()
    server_log = (folder / "server.log").open("w")
    process = subprocess.Popen(command, cwd=HERE, env=server_env(env, config, profile), stdout=server_log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    groups = {"server": process.pid, "client": None}
    sampler = Sampler(folder / "telemetry.jsonl", groups)
    sampler.start()
    try:
        wait_ready(process, port, config["serving"]["startup_timeout_s"], config["serving"]["served_model_name"])
        receipt["startup_s"] = round(time.monotonic() - started, 1)
        sampler.phase = "sanity"
        receipt["sanity"] = sanity(config)
        for concurrency in config["load"]["concurrencies"]:
            target = folder / f"load-c{concurrency}.json"
            command_load = load_command(pythons["tools"], config, concurrency, data, target)
            write_json(folder / f"load-c{concurrency}-command.json", command_load)
            sampler.phase = f"c{concurrency}"
            client_log = (folder / f"load-c{concurrency}.log").open("w")
            client = subprocess.Popen(command_load, cwd=HERE, env=env, stdout=client_log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            groups["client"] = client.pid
            try:
                code = client.wait(timeout=config["load"]["process_timeout_s"])
            finally:
                stop_group(client)
                client_log.close()
                groups["client"] = None
            if process.poll() is not None:
                raise RuntimeError(f"server died during c{concurrency}")
            receipt["loads"][str(concurrency)] = dict(exit_code=code, raw=target.name if target.exists() else None)
            if code or not target.exists():
                raise RuntimeError(f"GuideLLM c{concurrency} failed (exit {code}); see {client_log.name}")
        if phase == "screen" and profile in config.get("canary", {}).get("profiles", []):
            sampler.phase = "canary"
            try:
                receipt["canary"] = canary(config, data)
            except Exception as error:  # a canary failure must not discard the speed measurement
                receipt["canary"] = dict(error=f"{type(error).__name__}: {error}")
        receipt["status"] = "complete"
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        sampler.phase = "shutdown"
        stop_group(process)
        sampler.stop()
        server_log.close()
    receipt["finished_utc"] = utc_now()
    receipt["wall_s"] = round(time.monotonic() - started, 1)
    receipt["engine_log_lines"] = engine_lines(folder / "server.log")
    write_json(receipt_path, receipt)
    return receipt


def engine_lines(path):
    pattern = re.compile(r"error|warn|attention|backend|gdn|cuda.?graph|async|api.?server|stream.?interval|out of memory|rust|"
                         r"maximum concurrency|KV cache", re.I)
    lines = [line for line in path.read_text(errors="replace").splitlines() if pattern.search(line)]
    return lines[-120:]


# ---------------------------------------------------------------- analysis / packing

def analyze(pythons, output, env):
    run_logged([str(pythons["tools"]), str(HERE / "analyze.py"), str(output)], output / "analyze.log", env, timeout=1800)
    return read_json(output / "summary.json")


def confirm_candidates(summary, count):
    rows = [r for r in summary["runs"] if r["phase"] == "screen" and r.get("S")]
    rows.sort(key=lambda r: r["S"], reverse=True)
    return [(r["model"], r["profile"]) for r in rows[:count]]


def pack(output):
    files = [p for p in sorted(output.rglob("*")) if p.is_file() and p.name != "results-manifest.json"]
    write_json(output / "results-manifest.json", {str(p.relative_to(output)): sha256(p) for p in files})
    archive = output.parent / (output.name + ".tar.gz")
    with tarfile.open(archive.with_suffix(".gz.tmp"), "w:gz") as tar:
        tar.add(output, arcname=output.name)
    archive.with_suffix(".gz.tmp").replace(archive)
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    default_cache = Path("/workspace") if Path("/workspace").is_dir() else Path.home() / ".cache"
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("SPEED_SCREEN_CACHE", default_cache / "speed-screen-cache")))
    parser.add_argument("--port", type=int)
    parser.add_argument("--only", help="comma-separated model keys to keep from the matrix")
    args = parser.parse_args(argv)
    config = load_config()
    if args.port:
        config["serving"]["port"] = args.port
    if args.only:
        keep = set(args.only.split(","))
        config["matrix"] = [entry for entry in config["matrix"] if entry[0] in keep]
    output, cache = args.output.resolve(), args.cache.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "hardware.json", hardware())
    write_json(output / "config.json", config)
    env = base_environment(cache)
    log("installing pinned runtimes (first run ~5-10 min)")
    pythons = install(config, cache, output, env)
    log("downloading pinned model snapshots")
    snapshots = download(config, pythons, env, output)
    total = len(config["matrix"]) + config["confirm_top"]
    for index, (model, profile) in enumerate(config["matrix"], 1):
        log(f"[{index}/{total}] screen {model} / {profile}")
        result = execute_run(config, model, profile, "screen", snapshots[model], pythons, env, output)
        log(f"  -> {result['status']} {result.get('error', '')}")
    summary = analyze(pythons, output, env)
    for index, (model, profile) in enumerate(confirm_candidates(summary, config["confirm_top"]), len(config["matrix"]) + 1):
        log(f"[{index}/{total}] confirm {model} / {profile}")
        result = execute_run(config, model, profile, "confirm", snapshots[model], pythons, env, output)
        log(f"  -> {result['status']} {result.get('error', '')}")
    summary = analyze(pythons, output, env)
    archive = pack(output)
    log(f"DONE. Download this file: {archive}")
    print((output / "SUMMARY.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
