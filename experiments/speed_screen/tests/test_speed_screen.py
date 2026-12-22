import copy
import json
import math
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import threading
import textwrap
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import screen  # noqa: E402


def guidellm_report(tok_s, ttft_ms=300.0, usage=256, errored=0, text="hello world " * 40, n=4, span=30.0):
    requests = [dict(output=text, output_metrics=dict(text_tokens=usage), request_latency=1.0,
                     request_start_time=1000.0 + i * (span - 1.0) / max(n - 1, 1),
                     request_end_time=1001.0 + i * (span - 1.0) / max(n - 1, 1)) for i in range(n)]
    pct = dict(p50=ttft_ms * .9, p95=ttft_ms)
    return dict(benchmarks=[dict(duration=27.0, requests=dict(successful=requests, incomplete=[], errored=[]),
        metrics=dict(request_totals=dict(total=n + errored, successful=n, incomplete=0, errored=errored),
                     output_tokens_per_second=dict(successful=dict(mean=tok_s)),
                     time_to_first_token_ms=dict(successful=dict(percentiles=pct)),
                     inter_token_latency_ms=dict(successful=dict(percentiles=dict(p50=9.0)))))])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless((HERE / "bundle").is_dir(), "generated bundle is not in Git")
class ConfigTests(unittest.TestCase):
    def test_shipped_config_is_valid(self):
        config = screen.load_config()
        self.assertEqual(len(config["matrix"]), 26)
        self.assertNotIn("rust-si8", config["profiles"])
        self.assertEqual(config["judge_emulation_env"]["VLLM_USE_V2_MODEL_RUNNER"], "0")

    def test_rejects_mutable_revision_and_unknown_profile(self):
        config = screen.load_config()
        bad = copy.deepcopy(config)
        bad["models"]["qwen3-06b"]["revision"] = "main"
        with self.assertRaises(ValueError):
            screen.validate_config(bad)
        bad = copy.deepcopy(config)
        bad["matrix"].append(["qwen3-06b", "nope"])
        with self.assertRaises(ValueError):
            screen.validate_config(bad)
        bad = copy.deepcopy(config)
        bad["profiles"]["si8"] = ["--stream-interval", "8"]
        with self.assertRaises((ValueError, TypeError)):
            screen.validate_config(bad)
        bad = copy.deepcopy(config)
        bad["matrix"].append(list(bad["matrix"][0]))
        with self.assertRaises(ValueError):
            screen.validate_config(bad)

    def test_profile_args_come_last_so_dtype_override_wins(self):
        config = screen.load_config()
        argv = screen.server_command("/x/vllm", "/snap", config, "qwen35-08b", "bf16")
        dtypes = [argv[i + 1] for i, a in enumerate(argv) if a == "--dtype"]
        self.assertEqual(dtypes, ["float16", "bfloat16"])
        self.assertIn("--language-model-only", argv)
        argv = screen.server_command("/x/vllm", "/snap", config, "qwen25-05b", "si8-api4")
        self.assertEqual(argv[argv.index("--stream-interval") + 1], "8")
        self.assertEqual(argv[argv.index("--api-server-count") + 1], "4")
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "submission")
        env = screen.server_env({"PATH": "/bin"}, config, "rust")
        self.assertEqual(env["VLLM_USE_RUST_FRONTEND"], "1")
        self.assertEqual(env["VLLM_USE_V2_MODEL_RUNNER"], "0")
        self.assertNotIn("VLLM_USE_RUST_FRONTEND", screen.server_env({}, config, "si8"))

    def test_load_command_forces_256_usage_and_ignore_eos(self):
        config = screen.load_config()
        argv = screen.load_command("/py", config, 64, config["load"]["screen_data"], "/out.json")
        backend = json.loads(argv[argv.index("--backend") + 1])
        self.assertTrue(backend["extras"]["body"]["ignore_eos"])
        self.assertTrue(backend["extras"]["body"]["stream_options"]["include_usage"])
        self.assertIn("streams=64", argv[argv.index("--profile") + 1])
        self.assertEqual(argv[1], str(HERE / "load_driver.py"))


class TelemetryTests(unittest.TestCase):
    def test_proc_stat_with_spaces_and_parens_in_comm(self):
        text = "1234 (VLLM::Engine (core)) S 1 1200 1200 0 -1 4194560 10 0 0 0 150 50 0 0 20 0 3 0"
        self.assertEqual(screen.parse_proc_stat(text), ("VLLM::Engine (core)", 1200, 200))

    def test_cpu_delta_groups_and_new_processes(self):
        before = {10: ("api", 10, 100), 11: ("core", 10, 500), 20: ("guidellm", 20, 0)}
        after = {10: ("api", 10, 200), 11: ("core", 10, 600), 12: ("api2", 10, 50), 20: ("guidellm", 20, 50)}
        result = screen.cpu_delta(before, after, {"server": 10, "client": 20}, 1.0, 100)
        self.assertEqual(result["server"]["cpu_pct"], 200.0)  # new pid 12 has no baseline -> 0
        self.assertEqual(result["client"]["cpu_pct"], 50.0)
        self.assertNotIn("other", result)
        self.assertEqual(screen.cpu_delta(before, after, {"client": None}, 1, 100), {})

    def test_looks_broken(self):
        self.assertTrue(screen.looks_broken(""))
        self.assertTrue(screen.looks_broken("!!!!!!!!!!!!!!!!!!!!!!!!"))
        self.assertTrue(screen.looks_broken("a sentence then " + "x" * 20))
        self.assertFalse(screen.looks_broken("The sea is vast. Waves roll in."))


@unittest.skipUnless((HERE / "bundle").is_dir(), "generated bundle is not in Git")
class CanaryTests(unittest.TestCase):
    def test_similarity_drops_when_loaded_outputs_drift(self):
        config = screen.load_config()
        config["canary"]["background_streams"] = 4
        loaded_flag = threading.Event()

        def fake(cfg, prompt, max_tokens):
            if prompt in cfg["canary"]["prompts"] and loaded_flag.is_set():
                return "The answer drifts somewhere else entirely after the first words."
            return "The answer is stable and identical every single time we ask it."

        original_sleep = screen.time.sleep
        screen.time.sleep = lambda s: (loaded_flag.set(), original_sleep(0.05))
        try:
            result = screen.canary(config, config["load"]["screen_data"], execute=fake)
        finally:
            screen.time.sleep = original_sleep
        self.assertLess(result["mean_similarity"], 0.8)
        self.assertEqual(result["exact_pairs"], 0)
        self.assertEqual(result["pairs"], 8)
        self.assertGreater(result["background_completed"], 0)

    def test_canary_profiles_must_exist(self):
        config = screen.load_config()
        config["canary"]["profiles"] = ["nope"]
        with self.assertRaises(ValueError):
            screen.validate_config(config)


class AnalyzeTests(unittest.TestCase):
    def make_run(self, root, model, profile, c32, c64, status="complete", ttft=300.0):
        folder = root / "runs" / screen.run_id(model, profile, "screen")
        folder.mkdir(parents=True)
        (folder / "load-c32.json").write_text(json.dumps(guidellm_report(c32)))
        (folder / "load-c64.json").write_text(json.dumps(guidellm_report(c64, ttft_ms=ttft)))
        (folder / "telemetry.jsonl").write_text("\n".join(json.dumps(dict(phase="c64", gpu=dict(util_pct=u),
            cpu=dict(server=dict(cpu_pct=c, top=[dict(pid=1, comm="api", cpu_pct=c * .8)]))))
            for u, c in [(10, 10), (90, 150), (95, 160)]) + "\n")
        screen.write_json(folder / "receipt.json", dict(run=folder.name, model=model, profile=profile, phase="screen",
            status=status, sanity=dict(text="ok text", suspicious=False)))

    def test_summary_math_ranking_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, "qwen35-08b", "base", 4000.0, 6250.0)
            self.make_run(root, "smollm2-135m", "si8", 9000.0, 16000.0, ttft=900.0)
            screen.write_json(root / "hardware.json", dict(gpu="g", cpu_model="c", cpu_count=1, driver="d"))
            summary = analyze.main(root)
            rows = {r["model"]: r for r in summary["runs"]}
            self.assertAlmostEqual(rows["qwen35-08b"]["S"], 5000.0)
            self.assertAlmostEqual(rows["smollm2-135m"]["S"], 12000.0)
            self.assertFalse(rows["smollm2-135m"]["gates_proxy"]["ttft64_le_0_8"])
            self.assertTrue(rows["qwen35-08b"]["gates_proxy"]["usage_tokens_ge_243"])
            self.assertEqual(rows["qwen35-08b"]["telemetry"]["c64"]["gpu_util_mean"], 92.5)
            md = (root / "SUMMARY.md").read_text()
            self.assertLess(md.index("smollm2-135m"), md.index("| screen | qwen35-08b"))
            self.assertIn("Calibration: local qwen35-08b/base S=5000", md)
            self.assertEqual(screen.confirm_candidates(summary, 1), [("smollm2-135m", "si8")])

    def test_failed_run_has_no_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, "lfm2-350m", "api4", 1.0, 1.0, status="failed")
            summary = analyze.main(root)
            self.assertIsNone(summary["runs"][0]["S"])
            self.assertEqual(screen.confirm_candidates(summary, 3), [])

    def test_exhausted_prompt_pool_invalidates_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, "qwen25-05b", "base", 9654.0, 8463.0)
            folder = root / "runs" / "screen--qwen25-05b--base"
            (folder / "load-c64.json").write_text(json.dumps(guidellm_report(8463.0, span=13.4)))
            row = analyze.main(root)["runs"][0]
            self.assertTrue(row["pool_exhausted"])
            self.assertIsNone(row["S"])
            self.assertIn("exhausted", row["error"])
            self.assertAlmostEqual(row["loads"]["64"]["latency_estimate_tok_s"], 64 * 256 / 1.0)
            self.assertEqual(screen.confirm_candidates(analyze.main(root), 3), [])

    def test_invalid_report_is_recorded_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, "qwen3-06b", "base", 1.0, 1.0)
            (root / "runs" / "screen--qwen3-06b--base" / "load-c64.json").write_text("{}")
            row = analyze.main(root)["runs"][0]
            self.assertIn("error", row["loads"]["64"])
            self.assertIsNone(row["S"])


FAKE_VLLM = textwrap.dedent("""\
    #!{python}
    import json, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
    port = int(sys.argv[sys.argv.index("--port") + 1])
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self): self.reply(dict(data=[dict(id="submission")]))
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.reply(dict(choices=[dict(message=dict(content="The sea is calm. Boats drift."), finish_reason="length")],
                            usage=dict(completion_tokens=8)))
    HTTPServer(("127.0.0.1", port), H).serve_forever()
""")

FAKE_TOOLS = textwrap.dedent("""\
    #!{python}
    import json, sys
    out = [a for a in sys.argv if a.startswith("kind=json,path=")][0].split("path=", 1)[1]
    streams = int([a for a in sys.argv if a.startswith("kind=concurrent")][0].split("streams=")[1].split(",")[0])
    report = json.loads({report!r})
    report["benchmarks"][0]["metrics"]["output_tokens_per_second"]["successful"]["mean"] = 100.0 * streams
    open(out, "w").write(json.dumps(report))
""")


@unittest.skipUnless((HERE / "bundle").is_dir(), "generated bundle is not in Git")
class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "server/bin").mkdir(parents=True)
        (root / "tools/bin").mkdir(parents=True)
        vllm = root / "server/bin/vllm"
        vllm.write_text(FAKE_VLLM.format(python=sys.executable))
        tools = root / "tools/bin/python"
        tools.write_text(FAKE_TOOLS.format(python=sys.executable, report=json.dumps(guidellm_report(1.0))))
        for path in (vllm, tools):
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        self.pythons = dict(server=root / "server/bin/python", tools=tools)
        self.output = root / "out"
        self.config = screen.load_config()
        self.config["serving"]["port"] = free_port()
        self.config["serving"]["startup_timeout_s"] = 30

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_run_then_resume_without_restarting(self):
        result = screen.execute_run(self.config, "qwen25-05b", "base", "screen", Path("/snap"), self.pythons,
                                    dict(os.environ), self.output)
        self.assertEqual(result["status"], "complete", result.get("error"))
        self.assertFalse(result["sanity"]["suspicious"])
        self.assertEqual(sorted(result["loads"]), ["32", "64"])
        folder = self.output / "runs" / "screen--qwen25-05b--base"
        self.assertTrue((folder / "load-c64.json").exists())
        self.assertEqual(result["canary"]["mean_similarity"], 1.0)
        self.assertEqual(result["canary"]["exact_pairs"], 8)
        self.assertGreater(result["canary"]["background_completed"], 0)
        mtime = (folder / "receipt.json").stat().st_mtime_ns
        again = screen.execute_run(self.config, "qwen25-05b", "base", "screen", Path("/snap"), self.pythons,
                                   dict(os.environ), self.output)
        self.assertEqual(again, result)
        self.assertEqual((folder / "receipt.json").stat().st_mtime_ns, mtime)
        row = analyze.summarize_run(folder)
        self.assertAlmostEqual(row["S"], math.sqrt(3200 * 6400))

    def test_server_that_exits_is_recorded_as_failed(self):
        (self.pythons["server"].parent / "vllm").write_text(f"#!{sys.executable}\nraise SystemExit(3)\n")
        result = screen.execute_run(self.config, "lfm2-350m", "base", "screen", Path("/snap"), self.pythons,
                                    dict(os.environ), self.output)
        self.assertEqual(result["status"], "failed")
        self.assertIn("exited during startup", result["error"])


if __name__ == "__main__":
    unittest.main()
