import enum
import importlib
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ImportError:  # CI runs without torch
    torch = None


def load_module():
    """Import serving/lsm_visible_tokens.py; stub the vLLM interface when vLLM is not installed."""
    try:
        import vllm.v1.sample.logits_processor.interface  # noqa: F401
    except ImportError:
        class MoveDirectionality(enum.Enum):
            UNIDIRECTIONAL = enum.auto()
            SWAP = enum.auto()

        @dataclass(frozen=True)
        class BatchUpdate:
            batch_size: int
            removed: tuple
            added: tuple
            moved: tuple

        class LogitsProcessor:
            pass

        stubbed = ["vllm", "vllm.v1", "vllm.v1.sample", "vllm.v1.sample.logits_processor",
                 "vllm.v1.sample.logits_processor.interface"]
        for name in stubbed:
            sys.modules[name] = types.ModuleType(name)
        interface = sys.modules[stubbed[-1]]
        interface.MoveDirectionality = MoveDirectionality
        interface.BatchUpdate = BatchUpdate
        interface.LogitsProcessor = LogitsProcessor
    else:
        stubbed = []
    sys.path.insert(0, str(ROOT / "serving"))
    try:
        return importlib.import_module("lsm_visible_tokens")
    finally:
        sys.path.remove(str(ROOT / "serving"))
        sys.modules.pop("lsm_visible_tokens", None)
        for name in stubbed:  # keep the stub out of other tests
            sys.modules.pop(name, None)


@dataclass
class Params:
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    structured_outputs: object = None


@unittest.skipIf(torch is None, "torch is not installed")
class VisibleTokensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()
        cls.BatchUpdate, cls.Move = cls.mod.BatchUpdate, cls.mod.MoveDirectionality

    def make(self, ids=(0, 2)):
        proc = self.mod.VisibleTokensLogitsProcessor.__new__(self.mod.VisibleTokensLogitsProcessor)
        proc._init(ids, torch.device("cpu"))
        return proc

    def update(self, proc, removed=(), added=(), moved=(), size=4):
        proc.update_state(self.BatchUpdate(batch_size=size, removed=removed, added=added, moved=moved))

    def test_masks_only_ignore_eos_rows(self):
        proc = self.make()
        self.update(proc, added=[(0, Params(ignore_eos=True), [], []), (1, Params(), [], []),
                                 (2, Params(ignore_eos=True, skip_special_tokens=False), [], []),
                                 (3, Params(ignore_eos=True, structured_outputs=object()), [], [])])
        logits = proc.apply(torch.zeros(4, 5))
        self.assertTrue(torch.isneginf(logits[0, [0, 2]]).all())
        self.assertTrue(torch.isfinite(logits[0, [1, 3, 4]]).all())
        self.assertTrue(torch.isfinite(logits[1:]).all())

    def test_no_requests_is_identity(self):
        proc = self.make()
        self.update(proc, added=[(0, Params(), [], [])])
        logits = torch.randn(2, 5)
        self.assertTrue(torch.equal(proc.apply(logits.clone()), logits))

    def test_remove_replace_and_moves(self):
        proc = self.make()
        self.update(proc, added=[(0, Params(ignore_eos=True), [], []), (1, Params(), [], [])])
        self.update(proc, moved=[(0, 1, self.Move.SWAP)])
        self.assertEqual(proc.rows, {1})
        self.update(proc, moved=[(1, 3, self.Move.UNIDIRECTIONAL)])
        self.assertEqual(proc.rows, {3})
        self.update(proc, added=[(3, Params(), [], [])])  # slot reused by a normal request
        self.assertEqual(proc.rows, set())
        self.update(proc, added=[(2, Params(ignore_eos=True), [], [])])
        self.update(proc, removed=[2])
        self.assertEqual(proc.rows, set())
        logits = torch.zeros(4, 5)
        self.assertTrue(torch.equal(proc.apply(logits.clone()), logits))

    def test_swap_both_masked(self):
        proc = self.make()
        self.update(proc, added=[(0, Params(ignore_eos=True), [], []), (1, Params(ignore_eos=True), [], [])])
        self.update(proc, moved=[(0, 1, self.Move.SWAP)])
        self.assertEqual(proc.rows, {0, 1})

    def test_special_ids_from_tokenizer(self):
        class Added:
            def __init__(self, special):
                self.special = special

        class Tok:
            all_special_ids = [0, 2, 99]
            added_tokens_decoder = {2: Added(True), 5: Added(True), 6: Added(False), 200: Added(True)}

        self.assertEqual(self.mod.special_token_ids(Tok(), vocab_size=100), [0, 2, 5, 99])

    def test_submission_tokenizer_ids(self):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("revlze/qwen2.5-0.5b-lsm-r10",
                                                revision="d7aff01061fcbcc356d3bfb59e91e3eaa1a07b0b",
                                                local_files_only=True)
        except Exception as exc:  # not cached / transformers missing
            self.skipTest(f"submission tokenizer unavailable: {exc}")
        ids = self.mod.special_token_ids(tok, vocab_size=len(tok))
        self.assertIn(tok.convert_tokens_to_ids("<|im_end|>"), ids)
        self.assertIn(tok.eos_token_id, ids)
        self.assertEqual(tok.decode(ids, skip_special_tokens=True), "")
        letters = tok("hello world", add_special_tokens=False)["input_ids"]
        self.assertFalse(set(letters) & set(ids))


class ServeWiringTest(unittest.TestCase):
    def test_serve_loads_processor(self):
        serve = (ROOT / "serve.sh").read_text()
        self.assertIn("--logits-processors lsm_visible_tokens:VisibleTokensLogitsProcessor", serve)
        self.assertIn('PYTHONPATH="$SOURCE_DIR/serving', serve)
        self.assertIn("export VLLM_USE_V2_MODEL_RUNNER=0", serve)
        self.assertTrue((ROOT / "serving" / "lsm_visible_tokens.py").is_file())

    def test_flashinfer_sampler_off_on_every_host(self):
        # Unindented export: not inside the WSL-only branch (SM 12.x + host CUDA < 12.9 fails the JIT).
        serve = (ROOT / "serve.sh").read_text()
        self.assertIn("\nexport VLLM_USE_FLASHINFER_SAMPLER=0\n", serve)


if __name__ == "__main__":
    unittest.main()
