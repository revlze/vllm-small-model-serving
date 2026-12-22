import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "experiments/round09_check"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mixed = load(CHECK / "mixed_load.py", "round09_mixed_load")
CONFIG = json.loads((CHECK / "config.json").read_text())
THRESHOLDS = json.loads((CHECK / CONFIG["thresholds"]).read_text())
POLICY = dict(THRESHOLDS["mixed"], max_error_rate=THRESHOLDS["max_error_rate"])


def record(started, length=512, ttft=0.1, duration=2.0, tokens=256, error=None):
    return dict(started=started, finished=started + duration, ttft=ttft, length=length, error=error,
                text="", tpot=(duration - ttft) / (tokens - 1), counts=dict(model_retok=tokens, common_retok=tokens))


class ScoreTest(unittest.TestCase):
    def full_run(self, **overrides):
        rows = []
        for i in range(2000):  # 2000 attempts in the 60 s window, 1/4 long
            rows.append(record(10 + i * 0.03, length=1536 if i % 4 == 3 else 512, **overrides))
        return rows

    def test_passing_run(self):
        result = mixed.score(self.full_run(), POLICY)
        self.assertTrue(all(v["passed"] for v in result["verdicts"].values()), result["verdicts"])
        self.assertEqual(result["per_length"]["1536"]["attempts"], 500)
        self.assertEqual(set(result["verdicts"]), {"model_retok", "common_retok"})

    def test_warmup_requests_are_not_attempts_but_count_for_goodput(self):
        rows = [record(9.0, duration=2.0)]  # starts in warm-up, completes inside the window
        result = mixed.score(rows, POLICY)
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["completed_in_window"], 1)
        self.assertAlmostEqual(result["verdicts"]["common_retok"]["goodput"], 1 / 60)

    def test_completion_window_is_half_open_and_requires_done(self):
        rows = [record(9.0, duration=1.0), record(68.0, duration=2.0), dict(record(11.0), finished=None)]
        result = mixed.score(rows, POLICY)
        self.assertEqual(result["completed_in_window"], 1)
        self.assertAlmostEqual(result["verdicts"]["common_retok"]["goodput"], 1 / 60)

    def test_short_outputs_fail_visible_share_per_method(self):
        rows = self.full_run()
        for row in rows[::5]:  # 20% short only in the judge's count
            row["counts"]["common_retok"] = 230
        verdicts = mixed.score(rows, POLICY)["verdicts"]
        self.assertTrue(verdicts["model_retok"]["passed"])
        self.assertFalse(verdicts["common_retok"]["passed"])
        self.assertFalse(verdicts["common_retok"]["checks"]["visible_share"])
        self.assertTrue(verdicts["common_retok"]["checks"]["goodput"])

    def test_latency_limits(self):
        verdicts = mixed.score(self.full_run(ttft=0.9), POLICY)["verdicts"]
        self.assertFalse(verdicts["common_retok"]["checks"]["slo_share"])
        self.assertEqual(verdicts["common_retok"]["goodput"], 0)
        slow = mixed.score(self.full_run(duration=256 * 0.031), POLICY)["verdicts"]  # TPOT 31 ms
        self.assertFalse(slow["common_retok"]["checks"]["slo_share"])

    def test_joint_slo_excludes_short_outputs_even_with_good_latency(self):
        rows = [record(11.0), record(12.0, tokens=230)]
        rows[1]["counts"]["model_retok"] = 256
        result = mixed.score(rows, POLICY)
        self.assertEqual(result["per_length"]["512"]["slo_share"], dict(model_retok=1.0, common_retok=0.5))
        self.assertEqual(result["verdicts"]["model_retok"]["goodput"], 2 / 60)
        self.assertEqual(result["verdicts"]["common_retok"]["goodput"], 1 / 60)

    def test_errors_count_as_attempts(self):
        rows = self.full_run()
        for row in rows[:40]:
            row["error"] = "timeout"
        result = mixed.score(rows, POLICY)
        self.assertAlmostEqual(result["error_rate"], 0.02)
        self.assertFalse(result["verdicts"]["common_retok"]["checks"]["error_rate"])

    def test_too_few_long_attempts(self):
        rows = [record(10 + i * 0.1, length=1536 if i % 10 == 0 else 512) for i in range(590)]
        self.assertFalse(mixed.score(rows, POLICY)["verdicts"]["common_retok"]["checks"]["long_attempts"])


class JudgeMethodTest(unittest.TestCase):
    """Prompt, request and timing rules from round-09-10-reproduction.json."""

    encode = staticmethod(lambda text: text.split())
    decode = staticmethod(lambda ids: " ".join(ids))

    def pool(self, folder, lines=None):
        path = folder / "pool.jsonl"
        if lines is None:
            words = [f"word_{i}" for i in range(20000)]
            lines = [" ".join(words[i:i + 50]) for i in range(0, len(words), 50)]
        path.write_text("".join(json.dumps(dict(text=line)) + "\n" for line in lines))
        return path

    def test_prompts_carry_the_instruction_and_hit_the_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            order = mixed.request_order(random.Random(7), 200, [512, 1536], [3, 1])
            prompts = mixed.build_prompts(self.encode, self.decode, self.pool(Path(tmp)), 7, order)
        self.assertEqual({length for length, _ in prompts}, {512, 1536})
        for length, text in prompts:
            self.assertTrue(text.startswith("Summarize the following text in detail.\n\n"))
            self.assertLessEqual(abs(len(self.encode(text)) - length), mixed.LENGTH_TOLERANCE)
        self.assertEqual(len({tuple(self.encode(text)[:64]) for _, text in prompts}), len(prompts))

    def test_headings_and_short_source_lines_are_filtered_before_encoding(self):
        eligible = [" ".join([f"word_{i}"] * 50) for i in range(120)]
        filtered = ["  = heading " * 40, "  " + "x" * 200 + "  ", "short line"]

        def encode(text):
            self.assertFalse(any(line.strip() in text for line in filtered))
            return self.encode(text)

        with tempfile.TemporaryDirectory() as tmp:
            lines = ["  " + line + "  " for line in eligible] + filtered
            prompts = mixed.build_prompts(encode, self.decode, self.pool(Path(tmp), lines), 7, [512, 1536] * 25)
        for _, text in prompts:
            self.assertTrue(set(text.split("\n\n", 1)[1].split()) <= {f"word_{i}" for i in range(120)})

    def test_full_prompt_prefix_cannot_be_reused_at_another_length(self):
        prefix = " ".join(f"shared_{i}" for i in range(70))
        lines = [f"{prefix} " + f"distinct_{i} " * 40 for i in range(30)]
        with tempfile.TemporaryDirectory() as tmp:
            pool = self.pool(Path(tmp), lines)
            with self.assertRaisesRegex(ValueError, r"built \{512: 1\}, requested \{512: 1, 1536: 1\}"):
                mixed.build_prompts(self.encode, self.decode, pool, 7, [512, 1536])

    def test_prompts_are_reproducible_per_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = self.pool(Path(tmp))
            order = [512] * 20
            first = mixed.build_prompts(self.encode, self.decode, pool, 7, order)
            self.assertEqual(first, mixed.build_prompts(self.encode, self.decode, pool, 7, order))
            self.assertNotEqual(first, mixed.build_prompts(self.encode, self.decode, pool, 8, order))

    def test_separately_shuffled_request_orders_have_three_short_and_one_long_per_block(self):
        rng = random.Random(7)
        warmup = mixed.request_order(rng, 64, [512, 1536], [3, 1])
        measure = mixed.request_order(rng, 64, [512, 1536], [3, 1])
        self.assertNotEqual(warmup, measure)
        for order in (warmup, measure):
            self.assertEqual(len(order), 64)
            for start in range(0, len(order), 4):
                self.assertEqual(sorted(order[start:start + 4]), [512, 512, 512, 1536])

    def test_unreachable_length_is_an_error(self):
        doubles_long_text = lambda text: text.split() * (2 if len(text.split()) > 20 else 1)  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            pool = self.pool(Path(tmp))
            with self.assertRaises(ValueError):
                mixed.build_prompts(doubles_long_text, self.decode, pool, 7, [512])

    def test_request_body_matches_the_judge(self):
        body = mixed.request_body("hello", POLICY, 0.0)
        self.assertEqual(body["messages"], [dict(role="user", content=[dict(type="text", text="hello")])])
        self.assertEqual((body["model"], body["stream"], body["temperature"], body["ignore_eos"],
                          body["max_completion_tokens"]), ("submission", True, 0.0, True, 256))
        self.assertNotIn("stream_options", body)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["seed"], 0x2CF24DBA)
        self.assertEqual(body["seed"], mixed.request_body("hello", POLICY, 0.0)["seed"])
        self.assertNotEqual(body["seed"], mixed.request_body("hello!", POLICY, 0.0)["seed"])

    def test_counts_and_tpot_use_the_stripped_visible_text(self):
        row = dict(started=0.0, finished=3.0, ttft=0.2, last=2.75, text="  a b c d  \n", error=None)
        mixed.add_counts([row], lambda t: len(t), lambda t: len(t.split()))
        self.assertEqual(row["counts"], dict(model_retok=7, common_retok=4))
        self.assertAlmostEqual(row["tpot"], (2.75 - 0.2) / 3)

    def test_no_tpot_without_two_visible_tokens(self):
        row = dict(started=0.0, finished=1.0, ttft=0.2, last=0.2, text=" a ", error=None)
        mixed.add_counts([row], len, lambda t: len(t.split()))
        self.assertIsNone(row["tpot"])

    def test_errors_and_empty_visible_text_count_zero(self):
        rows = [dict(ttft=0.1, last=1, text="partial response", error="timeout"),
                dict(ttft=None, last=None, text="  \n", error=None)]
        count = mock.Mock(return_value=256)
        mixed.add_counts(rows, count, count)
        count.assert_not_called()
        for row in rows:
            self.assertEqual(row["counts"], dict(model_retok=0, common_retok=0))
            self.assertIsNone(row["tpot"])


class FakeChat(BaseHTTPRequestHandler):
    """Streams a whitespace-only fragment, then `tokens` one-word fragments; every `short_every`-th request
    makes only 100 of them visible (special tokens dropped). Whitespace fragments are not timed by the judge."""
    count = 0
    short_every = 5
    lock = threading.Lock()
    bodies = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps(dict(data=[dict(id="submission", root="fake", max_model_len=4096)])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with FakeChat.lock:
            FakeChat.count += 1
            number = FakeChat.count
            FakeChat.bodies.append(body)
        tokens = (body.get("max_completion_tokens") or body.get("max_tokens")) if body.get("ignore_eos") else 3
        visible = 100 if number % FakeChat.short_every == 0 else tokens
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=dict(role="assistant", content=" "))])).encode()
                         + b"\n\n")
        for i in range(tokens):
            delta = dict(content=" w") if i < visible else dict(content="")
            self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=delta)])).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class LoadClientTest(unittest.TestCase):
    def test_sse_first_choice_whitespace_timing_and_done_arrival(self):
        response = mock.MagicMock(status=200)
        response.__iter__.return_value = iter([
            b'data: {"choices":[{"delta":{"content":" "}},{"delta":{"content":"ignored"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" word"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" again"}}]}\n',
            b'data: {"choices":[{"delta":{"content":" "}}]}\n',
            b'data: [DONE]\n',
        ])
        stamps = [11, 12, 13, 14, 15]
        with (mock.patch.object(mixed.http.client, "HTTPConnection") as connection,
              mock.patch.object(mixed.time, "monotonic_ns", side_effect=[s * mixed.NS_PER_SECOND for s in stamps])):
            connection.return_value.getresponse.return_value = response
            row = mixed.stream_chat("http://unused", {}, 45, started_ns=10 * mixed.NS_PER_SECOND)
        self.assertIsNone(row["error"])
        self.assertEqual(row["text"], "  word again ")
        self.assertEqual((row["ttft"], row["last"], row["finished"]), (2, 3, 15 * mixed.NS_PER_SECOND))

    def test_phase_uses_request_start_and_resets_to_its_own_order(self):
        warmup = [(512, "warm one"), (1536, "warm two")]
        measure = [(1536, "measure one"), (512, "measure two")]
        sent = []

        def client(base_url, body, timeout, *, started_ns):
            sent.append(body["messages"][0]["content"][0]["text"])
            return dict(started=started_ns, finished=started_ns + 2 * mixed.NS_PER_SECOND)

        policy = dict(POLICY, concurrency=1, warmup_s=10, window_s=2)
        stamps = [0, 9, 10, 11, 12]
        with mock.patch.object(mixed.time, "monotonic_ns", side_effect=[s * mixed.NS_PER_SECOND for s in stamps]):
            records = mixed.run_load("http://unused", warmup, measure, policy, 0.0, client=client)
        self.assertEqual(sent, ["warm one", "measure one", "measure two"])
        self.assertEqual([(r["started"], r["prompt_phase"], r["prompt_index"]) for r in records],
                         [(9.0, "warmup", 0), (10.0, "measurement", 0), (11.0, "measurement", 1)])

    def test_closed_loop_against_fake_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        FakeChat.count, FakeChat.bodies = 0, []
        policy = dict(POLICY, concurrency=4, warmup_s=0.3, window_s=1.0, min_long_attempts=1, full_credit_goodput=1)
        rng = random.Random(7)
        warmup, measure = ([(length, f"{phase} {i}") for i, length in
                            enumerate(mixed.request_order(rng, 4000, [512, 1536], [3, 1]))]
                           for phase in ("warmup", "measurement"))
        records = mixed.run_load(f"http://127.0.0.1:{server.server_address[1]}", warmup, measure, policy, 0.0)
        mixed.add_counts(records, lambda t: len(t.split()), lambda t: len(t.split()))
        self.assertGreater(len(records), 10)
        self.assertTrue(all(r["error"] is None for r in records), {r["error"] for r in records})
        self.assertEqual({r["counts"]["common_retok"] for r in records}, {100, 256})
        self.assertTrue(all(r["ttft"] is not None and r["last"] >= r["ttft"] for r in records))
        sent = FakeChat.bodies[0]
        self.assertEqual(sent["messages"][0]["content"][0]["type"], "text")
        self.assertNotIn("stream_options", sent)
        result = mixed.score(records, policy)
        self.assertFalse(result["verdicts"]["common_retok"]["checks"]["visible_share"])  # 20% short

    def test_http_error_is_recorded(self):
        record = mixed.stream_chat("http://127.0.0.1:9", dict(model="x"), timeout=2)
        self.assertIsNotNone(record["error"])


class LmEvalTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "experiments/fit_round07"))  # check.py imports screen from lib/ in the bundle
        self.addCleanup(sys.path.remove, str(ROOT / "experiments/fit_round07"))
        self.check = load(CHECK / "check.py", "round09_check_module")

    def test_subsets_have_the_judge_sizes(self):
        picked = self.check.subsets(CONFIG["lm_eval"])
        self.assertEqual(len(picked["gsm8k"]["gsm8k"]), 200)
        self.assertEqual(len(picked["ifeval"]["ifeval"]), 200)
        self.assertEqual(len(picked["mmlu_pro"]), 14)
        self.assertTrue(all(len(v) == 10 and max(v) < 300 for v in picked["mmlu_pro"].values()))
        for task in picked.values():
            for indices in task.values():
                self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(picked, self.check.subsets(CONFIG["lm_eval"]))

    def test_local_draw_reuses_the_mmlu_pro_rng_in_published_subject_order(self):
        settings = CONFIG["lm_eval"]
        seed = settings["subset_seed"]
        subjects = ("biology", "business", "chemistry", "computer_science", "economics", "engineering",
                    "health", "history", "law", "math", "other", "philosophy", "physics", "psychology")
        rng = random.Random(f"{seed}:mmlu_pro")
        expected = {}
        for subject in subjects:
            expected[f"mmlu_pro_{subject}"] = sorted(rng.sample(range(300), 10))
        picked = self.check.subsets(settings)
        self.assertEqual(picked["mmlu_pro"], expected)
        for task, pool in (("gsm8k", 1319), ("ifeval", 541)):
            self.assertEqual(picked[task][task], sorted(random.Random(f"{seed}:{task}").sample(range(pool), 200)))

    def test_command_matches_the_judge(self):
        settings = CONFIG["lm_eval"]
        command = self.check.lmeval_command(Path("/py"), settings, "mmlu_pro", settings["tasks"]["mmlu_pro"],
                                            Path("/s.json"), Path("/out"))
        joined = " ".join(command)
        for part in ("--model local-chat-completions", "--tasks mmlu_pro", "--samples /s.json", "--apply_chat_template",
                     "--fewshot_as_multiturn", "--seed 1234", "--num_fewshot 0", "--gen_kwargs max_gen_toks=1024",
                     "num_concurrent=32,max_retries=3,tokenized_requests=False,tokenizer_backend=None"):
            self.assertIn(part, joined)
        gsm8k = " ".join(self.check.lmeval_command(Path("/py"), settings, "gsm8k", settings["tasks"]["gsm8k"],
                                                   Path("/s.json"), Path("/out")))
        self.assertNotIn("--num_fewshot", gsm8k)
        self.assertNotIn("--gen_kwargs", gsm8k)

    def test_metrics_are_the_judge_metrics(self):
        tasks = CONFIG["lm_eval"]["tasks"]
        self.assertEqual({t: s["metric"] for t, s in tasks.items()},
                         dict(gsm8k="exact_match,flexible-extract", ifeval="prompt_level_strict_acc,none",
                              mmlu_pro="exact_match,custom-extract"))
        self.assertEqual(set(tasks), set(THRESHOLDS["quality_gates"]))


class PackageTest(unittest.TestCase):
    def test_bundle_contents(self):
        packager = load(ROOT / "scripts/package_round09_check.py", "round09_package")
        try:
            files = packager.sources()
        except SystemExit as missing:  # untracked pool/tokenizer/nltk data absent in a clean checkout
            self.skipTest(str(missing))
        for name in ("check.py", "mixed_load.py", "lib/screen.py", "tools/run_lmeval.py", "runtime/tools/uv.lock",
                     "submission/serve.sh", "submission/serving/lsm_visible_tokens.py", CONFIG["thresholds"],
                     CONFIG["pool"], "submission/scripts/smoke_submission.py", "bundle/speed-tokenizer/tokenizer.json"):
            self.assertIn(name, files)

    def test_config_matches_thresholds(self):
        self.assertEqual(CONFIG["thresholds_schema"], THRESHOLDS["schema"])
        self.assertEqual(THRESHOLDS["round"], 10)
        self.assertEqual(CONFIG["seeds"], [20261128, 20261129])
        self.assertEqual(CONFIG["temperatures"], [0.0])


@unittest.skipUnless(os.environ.get("ROUND09_E2E") == "1", "set ROUND09_E2E=1 (needs transformers and the bundle data)")
class EndToEndTest(unittest.TestCase):
    """Whole check.py on the packed bundle with a fake prepare.sh/serve.sh and a shortened policy."""

    def test_check_py(self):
        packager = load(ROOT / "scripts/package_round09_check.py", "round09_package_e2e")
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, True)
        packager.build(work / "b.zip")
        with zipfile.ZipFile(work / "b.zip") as archive:
            archive.extractall(work)
        bundle = work / "round09_check"
        config = json.loads((bundle / "config.json").read_text())
        thresholds = json.loads((bundle / config["thresholds"]).read_text())
        thresholds["mixed"].update(warmup_s=1, window_s=3, min_long_attempts=1)
        (bundle / config["thresholds"]).write_text(json.dumps(thresholds))
        config.update(seeds=[20261128], temperatures=[0.0], startup_timeout_s=60)
        (bundle / "config.json").write_text(json.dumps(config))
        sub = bundle / "submission"
        (sub / "prepare.sh").write_text(
            "set -e\nS=\"$HF_HOME/hub/models--revlze--qwen2.5-0.5b-lsm-r10/snapshots/"
            "d7aff01061fcbcc356d3bfb59e91e3eaa1a07b0b\"\nmkdir -p \"$S\"\n"
            f"cp {bundle}/bundle/speed-tokenizer/* \"$S\"/\n")
        (sub / "fake_server.py").write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\nfrom http.server import ThreadingHTTPServer\n"
            "from test_round09_check import FakeChat\nFakeChat.short_every = 20\n"
            "ThreadingHTTPServer(('127.0.0.1', 8000), FakeChat).serve_forever()\n")
        (sub / "serve.sh").write_text(
            (sub / "serve.sh").read_text().split("\n", 1)[0] + "\n"
            + "\n".join(l for l in (ROOT / "serve.sh").read_text().splitlines() if l.startswith(("MODEL_KEY=", "MODEL_REVISION=")))
            + f"\nexec {sys.executable} fake_server.py {ROOT / 'tests'}\n")
        cache = work / "cache"
        venv = cache / "venv-tools/bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")  # keeps this interpreter's env
        (venv / "python").chmod(0o755)
        check = load(bundle / "check.py", "round09_check_e2e")
        check.screen.hardware = lambda: dict(gpu="fake", target_gpu_match=False)
        check.ensure_uv = lambda *a: Path(shutil.which("true"))
        check.tools_python = lambda *a: venv / "python"
        check.main(["--output", str(work / "results"), "--cache", str(cache), "--skip-lmeval"])
        receipt = json.loads((work / "results/receipt.json").read_text())
        run = receipt["mixed"]["seed20261128-t0"]
        self.assertTrue(run["common_retok"]["passed"], run)  # 5% short < the 10% allowed
        self.assertTrue((work / "results.tar.gz").is_file())


if __name__ == "__main__":
    unittest.main()
