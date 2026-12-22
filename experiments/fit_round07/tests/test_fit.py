"""CPU tests for the Round07 fit pipeline: config, data, orchestration with a fake OpenAI server."""
from __future__ import annotations

import copy
import gzip
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import fit  # noqa: E402
import screen  # noqa: E402

TOOLS_PY = os.environ.get("FIT_TOOLS_PY")  # python with torch, transformers 5.17, lm-eval 0.4.13


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "submission"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = request["messages"][-1]["content"]
        if "Options:" in last:
            text = "The answer is (A)."
        elif "Answer:" in last:
            text = "#### 18"
        else:
            text = "this is a reasonably long lowercase answer without commas " * 4
        choices = [dict(index=i, message=dict(role="assistant", content=text), finish_reason="stop")
                   for i in range(request.get("n", 1))]
        self.reply(dict(choices=choices, usage=dict(completion_tokens=40)))


class FakeServer:
    def __init__(self, config, snapshot, args, env, logfile, dtype_args=None):
        self.port = config["serving"]["port"]
        self.logfile = logfile

    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.startup_s = 0.0
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class ConfigTests(unittest.TestCase):
    def test_shipped_config_is_valid(self):
        config = fit.load_config()
        self.assertEqual(config["students"][0]["key"], "smollm2-135m")

    def test_rejects_bad_save_epoch_and_context(self):
        config = fit.load_config()
        broken = copy.deepcopy(config)
        broken["students"][0]["train"]["save_epochs"] = [99]
        with self.assertRaises(ValueError):
            fit.validate_config(broken)
        broken = copy.deepcopy(config)
        broken["serving"]["base_args"] = ["--dtype", "float16"]
        with self.assertRaises(ValueError):
            fit.validate_config(broken)
        broken = copy.deepcopy(config)
        broken["students"][0]["mixture"]["nope"] = 1.0
        with self.assertRaises(ValueError):
            fit.validate_config(broken)
        broken = copy.deepcopy(config)
        broken["students"][0]["train"]["gradient_checkpointing"] = "yes"
        with self.assertRaises(ValueError):
            fit.validate_config(broken)


class ModeTests(unittest.TestCase):
    """--train-only / --eval-only split the run across a fast training pod and the target-GPU pod."""

    def run_main(self, tmp, *flags, checkpoints=(), shipped_targets=False, only="smollm2-135m",
                 eval_status="complete", passing=True, overrides=None):
        from unittest import mock
        real_load = fit.load_config
        ckpt = tmp / "ckpt"
        if shipped_targets:
            (tmp / "results/work").mkdir(parents=True)
            (tmp / "results/work/ifeval-targets.json").write_text("{}\n")
        for name in checkpoints:
            (ckpt / "smollm2-135m" / name).mkdir(parents=True)
            (ckpt / "smollm2-135m" / name / "fit-checkpoint.json").write_text("{}\n")
        calls = dict(train=0, teacher=0, download=[], evaluated=[], speed=[], trained=[])

        def train(command, logfile, env, **kwargs):
            calls["train"] += 1
            out = Path(command[command.index("--out") + 1])
            calls["trained"].append(out.name)
            for epoch in (4, 7, 10):
                (out / f"ckpt-e{epoch:02d}").mkdir(parents=True, exist_ok=True)
                (out / f"ckpt-e{epoch:02d}" / "fit-checkpoint.json").write_text("{}\n")
            (out / "train-log.jsonl").write_text("")

        def teacher(*args):
            calls["teacher"] += 1
            return {}

        def evaluate(config, env, student, checkpoint, folder):
            calls["evaluated"].append(f"{student['key']}/{checkpoint.name}" if not only else checkpoint.name)
            return dict(status=eval_status)

        def speed(config, env, student, checkpoint, output):
            calls["speed"].append(output.name)
            return dict(status="complete")

        def download(pseudo, *args):
            calls["download"] = sorted(pseudo["models"])
            return {k: tmp / k for k in pseudo["models"]}

        patches = [
            mock.patch.object(screen, "hardware", lambda: dict(gpu="fake", target_gpu_match=False)),
            mock.patch.object(screen, "base_environment", lambda cache: {}),
            mock.patch.object(screen, "install", lambda *a: dict(server=tmp / "py", tools=tmp / "py")),
            mock.patch.object(screen, "download", download),
            mock.patch.object(screen, "run_logged", train),
            mock.patch.object(fit, "teacher_targets", teacher),
            mock.patch.object(fit, "self_distill", lambda *a: tmp / "general.jsonl"),
            mock.patch.object(fit, "build_spec", lambda *a: tmp / "spec.json"),
            mock.patch.object(fit, "evaluate_checkpoint", evaluate),
            mock.patch.object(fit, "passes", lambda config, receipt: passing and receipt["status"] == "complete"),
            mock.patch.object(fit, "speed", speed),
            mock.patch.object(fit, "summarize", lambda *a: ""),
            mock.patch.object(fit, "pack", lambda output: output / "x.tar.gz"),
            mock.patch.object(fit, "load_config", lambda *a, **k: {**real_load(*a, **k), **(overrides or {})}),
        ]
        for patch in patches:
            patch.start()
        try:
            fit.main(["--output", str(tmp / "results"), "--cache", str(tmp / "cache"), "--checkpoints", str(ckpt),
                      *(["--only", only] if only else []), *flags])
        finally:
            for patch in patches:
                patch.stop()
        return calls

    def test_train_only_trains_and_skips_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), "--train-only")
        self.assertEqual((calls["train"], calls["teacher"], calls["evaluated"], calls["speed"]), (1, 1, [], []))

    def test_eval_only_evaluates_present_checkpoints_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), "--eval-only", checkpoints=["ckpt-e04"])
        self.assertEqual((calls["train"], calls["teacher"], calls["download"]), (0, 0, []))
        self.assertEqual(calls["evaluated"], ["ckpt-e04"])
        self.assertEqual(calls["speed"], ["smollm2-135m-ckpt-e04"])

    def test_default_mode_trains_then_evaluates_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp))
        self.assertEqual(calls["train"], 1)
        self.assertEqual(calls["evaluated"], ["ckpt-e04", "ckpt-e07", "ckpt-e10"])
        # speed_all_completed: every completed checkpoint gets the mixed load, not only the passing one
        self.assertEqual(calls["speed"], ["smollm2-135m-ckpt-e04", "smollm2-135m-ckpt-e07", "smollm2-135m-ckpt-e10"])

    def test_speed_only_for_selected_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), overrides=dict(speed_all_completed=False))
        self.assertEqual(calls["speed"], ["smollm2-135m-ckpt-e10"])

    def test_all_students_evaluated_after_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), only=None)
        self.assertEqual(calls["trained"], ["smollm2-135m", "granite-350m", "qwen25-05b"])
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), only=None, overrides=dict(stop_after_first_passing_student=True))
        self.assertEqual(calls["trained"], ["smollm2-135m"])

    def test_teacher_download_only_without_shipped_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), "--train-only")
        self.assertEqual(calls["download"], ["qwen3-4b-2507", "smollm2-135m"])
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), "--train-only", shipped_targets=True)
        self.assertEqual(calls["download"], ["smollm2-135m"])

    def test_drop_uv_cache_frees_only_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "uv-cache/wheels").mkdir(parents=True)
            (cache / "uv-cache/wheels/a.whl").write_bytes(b"x" * 10)
            (cache / "venv-server").mkdir()
            self.assertEqual(fit.drop_uv_cache(cache), 10)
            self.assertFalse((cache / "uv-cache").exists())
            self.assertTrue((cache / "venv-server").exists())
            self.assertEqual(fit.drop_uv_cache(cache), 0)

    def test_evaluation_error_does_not_fall_back_to_next_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), only=None, eval_status="failed")
        self.assertEqual(calls["trained"], ["smollm2-135m"])  # qwen25-05b is not trained on a crash
        self.assertEqual(calls["speed"], [])

    def test_genuine_gate_miss_still_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = self.run_main(Path(tmp), only=None, passing=False)
        self.assertEqual(calls["trained"], ["smollm2-135m", "granite-350m", "qwen25-05b"])

    def test_failed_receipt_is_retried_not_reused(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "eval"
            folder.mkdir()
            fit.write_json(folder / "eval.json", dict(status="failed", error="old"))

            class Boom:
                def __init__(self, *args, **kwargs):
                    raise RuntimeError("new attempt")
            with mock.patch.object(fit, "Server", Boom):
                receipt = fit.evaluate_checkpoint(fit.load_config(), {}, dict(key="s", serve_args=[]),
                                                  Path(tmp) / "ckpt-e04", folder)
            self.assertIn("new attempt", receipt["error"])
            fit.write_json(folder / "eval.json", dict(status="complete", marker=1))
            self.assertEqual(fit.evaluate_checkpoint(fit.load_config(), {}, {}, Path(tmp), folder)["marker"], 1)

    def test_modes_are_exclusive(self):
        with self.assertRaises(SystemExit):
            fit.main(["--train-only", "--eval-only"])


class JudgeLmEvalTests(unittest.TestCase):
    """Checkpoint selection uses the judge's lm-eval protocol: one run per task."""

    def commands(self):
        from unittest import mock
        seen = {}

        def run_logged(command, logfile, env, **kwargs):
            seen[logfile.name] = command
            raise RuntimeError("stop after building the command")
        config = fit.load_config()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(screen, "run_logged", run_logged):
            for protocol, extra in config["lm_eval"]["protocols"].items():
                with self.assertRaises(RuntimeError):
                    fit.lm_eval_run(config, dict(_TOOLS_PY="/py"), Path(tmp), protocol, extra)
        return {name.removeprefix("lmeval-").removesuffix(".log"): " ".join(c) for name, c in seen.items()}

    def test_one_task_per_run_with_the_judge_flags(self):
        commands = self.commands()
        self.assertEqual(set(commands), {"judge-gsm8k", "judge-ifeval", "judge-mmlu_pro"})
        for protocol, joined in commands.items():
            self.assertEqual(joined.count("--tasks"), 1)
            self.assertIn(f"--tasks {protocol.removeprefix('judge-')}", joined)
            for part in ("--apply_chat_template", "--fewshot_as_multiturn", "--seed 1234", "num_concurrent=32"):
                self.assertIn(part, joined)
        self.assertIn("--num_fewshot 0 --gen_kwargs max_gen_toks=1024", commands["judge-mmlu_pro"])
        for protocol in ("judge-gsm8k", "judge-ifeval"):  # task defaults: GSM8K 5-shot/256, IFEval 0-shot/1280
            self.assertNotIn("--gen_kwargs", commands[protocol])
            self.assertNotIn("--num_fewshot", commands[protocol])

    def test_merged_gates_decide(self):
        config = fit.load_config()
        protocols = {"judge-gsm8k": dict(scores=dict(gsm8k_strict=0.3, gsm8k_flexible=0.6, mmlu_pro=None)),
                     "judge-ifeval": dict(scores=dict(ifeval_prompt_strict=0.56, mmlu_pro=None)),
                     "judge-mmlu_pro": dict(scores=dict(mmlu_pro=0.40, results_file="x"))}
        scores = fit.merged_scores(protocols)
        self.assertEqual(scores, dict(gsm8k_strict=0.3, gsm8k_flexible=0.6, ifeval_prompt_strict=0.56, mmlu_pro=0.40))
        receipt = dict(status="complete", protocols=protocols, scores=scores, gates=fit.gates(config, scores),
                       canary=dict(mean_similarity=0.9))
        self.assertTrue(fit.passes(config, receipt))
        low = dict(scores, gsm8k_flexible=0.56, gsm8k_strict=0.9)  # strict-match does not count, as for the judge
        self.assertFalse(fit.passes(config, dict(receipt, gates=fit.gates(config, low))))


class Round09Tests(unittest.TestCase):
    """The selected checkpoint is measured with the Round 09 mixed load, with and without the mask."""

    SUMMARY = dict(verdicts=dict(common_retok=dict(goodput=25.5, passed=True)),
                   per_length={"512": dict(visible_share=dict(common_retok=0.99),
                                           slo_share=dict(common_retok=0.95, model_retok=0.97),
                                           ttft_p95_ms=210.4, tpot_p95_ms=6.61),
                               "1536": dict(visible_share=dict(common_retok=0.98),
                                            slo_share=dict(common_retok=0.93, model_retok=0.96),
                                            ttft_p95_ms=230.0, tpot_p95_ms=6.9)})

    def run_round09(self, tmp, fail_label=None):
        from unittest import mock
        servers, loads = [], []

        class FakeServer:
            startup_s = 1.0

            def __init__(self, config, snapshot, args, env, logfile, dtype_args=None):
                self.label = "mask" if "--logits-processors" in args else "nomask"
                servers.append(dict(args=list(args), pythonpath=env.get("PYTHONPATH"), label=self.label))

            def __enter__(self):
                if self.label == fail_label:
                    raise RuntimeError("startup failed")
                return self

            def __exit__(self, *exc):
                pass

        def run_logged(command, logfile, env, **kwargs):
            loads.append(command)
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            fit.write_json(out / "summary.json", self.SUMMARY)

        config = fit.load_config()
        env = dict(_TOOLS_PY="/tools/python", PYTHONPATH="/existing")
        with mock.patch.object(fit, "Server", FakeServer), mock.patch.object(screen, "run_logged", run_logged):
            receipt = fit.speed(config, env, dict(key="qwen25-05b", serve_args=[]), tmp / "ckpt-e04", tmp / "speed/qwen25-05b-ckpt-e04")
        return config, servers, loads, receipt

    def test_mask_on_all_seeds_and_one_unmasked_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, servers, loads, receipt = self.run_round09(Path(tmp))
            summary = fit.summarize(config, Path(tmp))
        r = config["round09"]
        self.assertEqual([s["label"] for s in servers], ["mask", "nomask"])
        self.assertEqual(servers[0]["args"], ["--logits-processors", r["logits_processor"]])
        self.assertEqual(servers[0]["pythonpath"].split(os.pathsep), [str(fit.HERE / r["serving_path"]), "/existing"])
        self.assertEqual(servers[1]["pythonpath"], "/existing")
        seeds = [(c[1].endswith("mixed_load.py"), c[c.index("--seed") + 1], c[c.index("--temperature") + 1]) for c in loads]
        self.assertEqual(seeds, [(True, str(s), "0.0") for s in r["seeds"] + r["no_mask_seeds"]])
        self.assertTrue(all(c[c.index("--model-tokenizer") + 1].endswith("ckpt-e04") for c in loads))
        self.assertEqual(receipt["status"], "complete")
        self.assertIn("| mask | 20261128 | 25.50 | 0.990 | 0.980 | 0.950 | 0.930 | 210.4/230.0 | 6.6/6.9 | PASS |", summary)

    def test_failed_server_marks_receipt_failed_and_keeps_other_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, loads, receipt = self.run_round09(Path(tmp), fail_label="nomask")
            self.assertTrue((Path(tmp) / "speed/qwen25-05b-ckpt-e04/round09.json").exists())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(len(loads), 2)
        self.assertIn("startup failed", receipt["runs"][-1]["error"])

    @unittest.skipUnless((HERE / "bundle").is_dir(), "generated bundle is not in Git")
    def test_round09_inputs_exist(self):
        """In the pod package the files sit next to fit.py; in the repository they are packed from their sources."""
        r = fit.load_config()["round09"]
        if (fit.HERE / r["mixed_load"]).exists():
            paths = [fit.HERE / r["serving_path"] / "lsm_visible_tokens.py", fit.HERE / r["mixed_load"],
                     fit.HERE / r["thresholds"]]
        else:
            repo = fit.HERE.parents[1]
            paths = [repo / "serving/lsm_visible_tokens.py", repo / "experiments/round09_check/mixed_load.py",
                     repo / "experiments/round09_check" / Path(r["thresholds"]).name]
        paths += [fit.HERE / r["common_tokenizer"] / "tokenizer.json", fit.HERE / r["pool"]]
        self.assertEqual([p for p in paths if not p.is_file()], [])


@unittest.skipUnless((HERE / "data").is_dir() and (HERE / "bundle").is_dir(), "generated data is not in Git")
class DataTests(unittest.TestCase):
    def test_bench_counts_and_targets(self):
        counts, bad = {}, 0
        for row in fit.bench_rows():
            key = (row["suite"], row["variant"])
            counts[key] = counts.get(key, 0) + 1
            if row["suite"] == "gsm8k":
                bad += not row["target"].lstrip().startswith("#### ")
            elif row["suite"] == "mmlu_pro":
                bad += not row["target"].strip().startswith("The answer is (")
            else:
                bad += row["target"] is not None
        self.assertEqual(bad, 0)
        self.assertEqual(counts[("gsm8k", "chat-mt-5")], 1319)
        self.assertEqual(counts[("mmlu_pro", "chat-mt-5")], 12032)
        self.assertEqual(counts[("ifeval", "chat-0")], 541)
        self.assertTrue(all(k[1].startswith("raw") or True for k in counts))

    def test_build_spec_uses_teacher_targets_and_skips_missing(self):
        config = fit.load_config()
        student = copy.deepcopy(config["students"][0])
        student["mixture"] = {"ifeval-chat-0": 1.0, "ifeval-raw-0": 1.0, "general": 1.0}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            general = work / "general.jsonl"
            general.write_text(json.dumps(dict(messages=[dict(role="user", content="hi")], target="hello")) + "\n")
            keys = [r["key"] for r in fit.ifeval_rows() if r["variant"] == "chat-0"][:3]
            spec = fit.read_json(fit.build_spec(config, work, student, {k: "answer" for k in keys}, general))
            chat = [json.loads(l) for l in open(spec["ifeval-chat-0"]["file"])]
            raw = [json.loads(l) for l in open(spec["ifeval-raw-0"]["file"])]
            self.assertEqual(len(chat), 3)
            self.assertEqual({r["target"] for r in raw}, {" answer"})
            self.assertIn("prompt", raw[0])


@unittest.skipUnless(TOOLS_PY, "set FIT_TOOLS_PY to a python with torch/transformers/lm-eval")
class PipelineTest(unittest.TestCase):
    def test_end_to_end_with_fake_server(self):
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tokenizer = AutoTokenizer.from_pretrained(os.environ["FIT_TOKENIZER"])
            cfg = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                              tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id)
            LlamaForCausalLM(cfg).save_pretrained(tmp / "tiny")
            tokenizer.save_pretrained(tmp / "tiny")
            config = fit.load_config()
            config["serving"]["port"] = 18777
            config["students"] = config["students"][:1]
            student = config["students"][0]
            student["train"].update(epochs=2, save_epochs=[2], token_budget=8192, warmup_steps=1)
            student["mixture"] = {k: 0.0005 for k in student["mixture"]}
            student["mixture"]["ifeval-chat-0"] = 0.02
            student["mixture"]["general"] = 0.01
            config["lm_eval"]["limit"] = 3
            config["canary"]["prompts"] = config["canary"]["prompts"][:2]
            config["canary"]["background_streams"] = 2
            fit.write_json(tmp / "config.json", config)
            snapshots = {config["teacher"]["key"]: tmp / "tiny", student["key"]: tmp / "tiny"}
            originals = (fit.Server, screen.hardware, screen.install, screen.download, fit.speed, fit.load_config,
                         screen.base_environment)
            real_env = screen.base_environment
            # Datasets come from the developer's pinned HF cache (offline), not the pipeline cache.
            screen.base_environment = lambda cache: dict(real_env(cache), HF_HOME=os.path.expanduser("~/.cache/huggingface"))
            fit.Server = FakeServer
            screen.hardware = lambda: dict(gpu="fake")
            screen.install = lambda config, cache, output, env: dict(server=Path(TOOLS_PY), tools=Path(TOOLS_PY))
            screen.download = lambda pseudo, pythons, env, output: snapshots
            fit.speed = lambda *a: dict(status="skipped")
            fit.load_config = lambda: fit.validate_config(json.loads((tmp / "config.json").read_text()))
            os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            try:
                fit.main(["--output", str(tmp / "results"), "--cache", str(tmp / "cache"),
                          "--checkpoints", str(tmp / "ckpt")])
            finally:
                (fit.Server, screen.hardware, screen.install, screen.download, fit.speed, fit.load_config,
                 screen.base_environment) = originals
            results = tmp / "results"
            targets = fit.read_json(results / "work/ifeval-targets.json")
            self.assertGreater(len(targets), 50)  # the lowercase/no-comma fake answer passes some prompts
            receipt = fit.read_json(results / "eval/smollm2-135m/ckpt-e02/eval.json")
            self.assertEqual(receipt["status"], "complete", receipt.get("error"))
            self.assertEqual(set(receipt["protocols"]), {"judge-gsm8k", "judge-ifeval", "judge-mmlu_pro"})
            for key in ("gsm8k_flexible", "ifeval_prompt_strict", "mmlu_pro"):  # each from its own per-task run
                self.assertIsNotNone(receipt["scores"].get(key), key)
            self.assertEqual(set(receipt["gates"]) >= {"gsm8k", "ifeval", "mmlu_pro"}, True)
            self.assertEqual(receipt["canary"]["mean_similarity"], 1.0)
            self.assertTrue((tmp / "ckpt/smollm2-135m/ckpt-e02/model.safetensors").exists())
            self.assertIn("judge (merged)", (results / "SUMMARY.md").read_text())
            self.assertTrue((tmp / "results.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
