"""CPU regression tests for train.py: chunked loss, vectorized collate, checkpointing choice, a tiny run."""
from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import train  # noqa: E402

try:
    import torch
except ImportError:  # the pod-side venv has torch; the plain CPU checks do not
    torch = None
try:
    import transformers
except ImportError:
    transformers = None


def reference_collate(batch, pad_id):
    """The original per-token loop, kept as the oracle for the vectorized collate."""
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    rows, cols, labels = [], [], []
    for i, (ids, n_target) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(list(ids))
        mask[i, :len(ids)] = 1
        for position in range(len(ids) - n_target, len(ids)):
            rows.append(i)
            cols.append(position - 1)
            labels.append(ids[position])
    return input_ids, mask, torch.tensor(rows), torch.tensor(cols), torch.tensor(labels)


@unittest.skipIf(torch is None, "torch not installed")
class TargetLossTest(unittest.TestCase):
    def grads(self, chunk):
        torch.manual_seed(0)
        head = torch.nn.Linear(16, 97, bias=False)
        hidden = torch.randn(37, 16, requires_grad=True)
        labels = torch.randint(0, 97, (37,))
        if chunk is None:
            loss = torch.nn.functional.cross_entropy(head(hidden).float(), labels)
        else:
            loss = train.target_loss(head, hidden, labels, chunk, torch)
        loss.backward()
        return loss.detach(), hidden.grad, head.weight.grad

    def test_chunked_matches_full(self):
        reference = self.grads(None)
        for chunk in (1, 5, 36, 37, 4096):  # uneven tail, exact fit, single chunk
            for got, want in zip(self.grads(chunk), reference):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@unittest.skipIf(torch is None, "torch not installed")
class CollateTest(unittest.TestCase):
    def test_matches_reference_loop(self):
        batch = [(array("i", [5, 6, 7, 8, 9]), 2), (array("i", [1, 2, 3]), 1), ([4, 4, 4, 4, 4, 4, 4], 6)]
        for got, want in zip(train.collate(batch, 0, torch, "cpu"), reference_collate(batch, 0)):
            self.assertTrue(torch.equal(got, want), (got, want))

    def test_rejects_rows_without_prompt_or_target(self):
        for row in ((array("i", [1, 2]), 2), (array("i", [1, 2]), 0)):
            with self.assertRaises(ValueError):
                train.collate([row], 0, torch, "cpu")

    def test_largest_batch_and_explicit_checkpointing(self):
        small, wide = [(array("i", [1] * 4), 1)] * 2, [(array("i", [1] * 9), 1)] * 2
        self.assertIs(train.largest_batch([[small], [wide]]), wide)
        for setting, expected in ((True, True), (False, False), ("auto", False)):  # "auto" on CPU: no probe
            self.assertIs(train.use_checkpointing(setting, None, [], 0, 8, torch, "cpu", None), expected)


@unittest.skipIf(torch is None or transformers is None, "torch/transformers not installed")
class ModelLossTest(unittest.TestCase):
    """batch_loss (model.model + lm_head, chunked) must equal the model's own forward loss: Granite divides
    the logits by config.logits_scaling inside ForCausalLM.forward, which a bare lm_head call would skip."""

    def own_loss(self, model, tensors):
        input_ids, mask, rows, cols, labels = tensors
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids, attention_mask=mask).logits
        return torch.nn.functional.cross_entropy(logits[rows, cols].float(), labels)

    def check(self, model):
        torch.manual_seed(1)
        model.eval()
        batch = [(array("i", torch.randint(5, 90, (9,)).tolist()), 4), (array("i", torch.randint(5, 90, (6,)).tolist()), 2)]
        tensors = train.collate(batch, 0, torch, "cpu")
        with torch.no_grad():
            torch.testing.assert_close(train.batch_loss(model, tensors, 3, torch, "cpu"), self.own_loss(model, tensors),
                                       rtol=2e-3, atol=2e-3)

    def test_granite_logits_scaling(self):
        from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM
        cfg = GraniteMoeHybridConfig(vocab_size=97, hidden_size=32, intermediate_size=64, shared_intermediate_size=64,
                                     num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                     layer_types=["attention", "attention"], num_local_experts=0, num_experts_per_tok=0,
                                     mamba_n_heads=4, mamba_d_head=16, mamba_expand=2,  # unused (attention only)
                                     logits_scaling=4.0, embedding_multiplier=12.0, residual_multiplier=0.263,
                                     attention_multiplier=0.015625, tie_word_embeddings=True, max_position_embeddings=64)
        torch.manual_seed(0)
        model = GraniteMoeHybridForCausalLM(cfg)
        self.assertEqual(model.config.logits_scaling, 4.0)
        self.check(model)

    def test_model_without_logits_scaling(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        self.check(LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                                num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)))


@unittest.skipIf(torch is None or transformers is None, "torch/transformers not installed")
class TinyRunTest(unittest.TestCase):
    TRAIN = dict(epochs=3, save_epochs=[2, 3], lr=1e-3, min_lr_ratio=0.1, warmup_steps=1, token_budget=256,
                 max_len=512, weight_decay=0.0, grad_clip=1.0, gradient_checkpointing="auto", loss_chunk=3,
                 log_every=2, resume_every=2)

    def setUp(self):
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp = tmp = Path(self.tmp_dir.name)
        tokenizer = AutoTokenizer.from_pretrained(HERE / "bundle/speed-tokenizer")
        cfg = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
                          tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id)
        torch.manual_seed(0)
        LlamaForCausalLM(cfg).save_pretrained(tmp / "tiny")
        tokenizer.save_pretrained(tmp / "tiny")
        rows = tmp / "rows.jsonl"
        with rows.open("w") as stream:
            for i in range(12):
                stream.write(json.dumps(dict(messages=[dict(role="user", content=f"Add {i} and {i}.")],
                                             target=f"#### {2 * i}")) + "\n")
                stream.write(json.dumps(dict(prompt=f"Q: {i}+1?\nA:", target=f" {i + 1}")) + "\n")
        (tmp / "spec.json").write_text(json.dumps({"mix": dict(file=str(rows), fraction=1.5)}))

    def tearDown(self):
        self.tmp_dir.cleanup()

    def train(self, out, crash_after=None, **overrides):
        (self.tmp / "cfg.json").write_text(json.dumps(dict(self.TRAIN, **overrides)))
        env = dict(os.environ)
        env.pop(train.CRASH_HOOK, None)
        if crash_after:
            env[train.CRASH_HOOK] = str(crash_after)
        return subprocess.run([sys.executable, str(HERE / "train.py"), "--model", str(self.tmp / "tiny"),
                               "--spec", str(self.tmp / "spec.json"), "--train-config", str(self.tmp / "cfg.json"),
                               "--out", str(self.tmp / out)], env=env, capture_output=True, text=True)

    def events(self, out):
        return [json.loads(line) for line in (self.tmp / out / "train-log.jsonl").read_text().splitlines()]

    def weights(self, out, name):
        from safetensors.torch import load_file
        return load_file(str(self.tmp / out / name / "model.safetensors"))

    def test_trains_and_saves_on_cpu(self):
        self.assertEqual(self.train("out").returncode, 0)
        events = self.events("out")
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[:2], ["data", "plan"])
        self.assertEqual(kinds[-2:], ["saved", "done"])
        self.assertEqual(kinds.count("epoch"), 3)
        steps = [e for e in events if e["event"] == "step"]
        self.assertEqual(steps[-1]["step"], events[1]["steps"])
        self.assertTrue(all(e["loss"] > 0 for e in steps))
        self.assertTrue((self.tmp / "out/ckpt-e03/model.safetensors").exists())
        self.assertFalse((self.tmp / "out/resume").exists())  # cleaned up after "done"

    def test_killed_run_resumes_to_identical_weights(self):
        self.assertEqual(self.train("straight").returncode, 0)
        plan = self.events("straight")[1]
        first_epoch = plan["steps_per_epoch"][0]
        # Mid-epoch-2 kill (last state two steps back) and a kill right after epoch 1 closed.
        for out, crash in (("mid", first_epoch + 3), ("boundary", first_epoch)):
            killed = self.train(out, crash_after=crash)
            self.assertNotEqual(killed.returncode, 0)
            self.assertTrue((self.tmp / out / "resume/state.pt").exists())
            self.assertEqual(self.train(out).returncode, 0)
            resumed = [e for e in self.events(out) if e["event"] == "resumed"]
            self.assertEqual(len(resumed), 1)
            self.assertLessEqual(resumed[0]["step"], crash)
            for name in ("ckpt-e02", "ckpt-e03"):
                want, got = self.weights("straight", name), self.weights(out, name)
                self.assertEqual(want.keys(), got.keys())
                for key in want:
                    self.assertTrue(torch.equal(want[key], got[key]), f"{out}/{name}/{key}")
            epochs = [e for e in self.events(out) if e["event"] == "epoch"]
            straight = [e for e in self.events("straight") if e["event"] == "epoch"]
            self.assertEqual([e["mean_loss"] for e in epochs], [e["mean_loss"] for e in straight])

    def test_refuses_state_from_different_hyper_parameters(self):
        self.assertNotEqual(self.train("out", crash_after=3).returncode, 0)
        changed = self.train("out", lr=5e-4)
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("different data or hyper-parameters", changed.stderr)
        self.assertEqual(self.train("out", loss_chunk=7, log_every=1).returncode, 0)  # speed knobs may change


if __name__ == "__main__":
    unittest.main()
