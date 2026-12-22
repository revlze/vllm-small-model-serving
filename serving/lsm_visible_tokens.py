"""vLLM logits processor: keep ignore_eos generations visible.

With ignore_eos=true vLLM keeps decoding after the model's natural end. A small fine-tuned model
then tends to emit <|im_end|>/<|endoftext|> and other special tokens, which skip_special_tokens
removes from the streamed text, so the response holds fewer visible tokens than max_tokens.

For requests with ignore_eos=true and skip_special_tokens=true (the default) this processor sets the
logits of all special tokens to -inf, so every generated token is visible text. Requests without
ignore_eos (lm-eval, normal chat) are not touched; up to the first special token the model would have
emitted, sampling is unchanged.

Loaded by serve.sh with --logits-processors lsm_visible_tokens:VisibleTokensLogitsProcessor
(vLLM 0.29 V1 interface, vllm/v1/sample/logits_processor/interface.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import torch
from vllm.v1.sample.logits_processor.interface import BatchUpdate, LogitsProcessor, MoveDirectionality

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.config import VllmConfig


def special_token_ids(tokenizer, vocab_size: int) -> list[int]:
    """Ids the detokenizer drops with skip_special_tokens: all_special_ids plus added special tokens."""
    ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    ids.update(index for index, token in added.items() if getattr(token, "special", False))
    return sorted(index for index in ids if 0 <= index < vocab_size)


def masks_request(params: "SamplingParams") -> bool:
    return bool(
        params.ignore_eos
        and params.skip_special_tokens
        and getattr(params, "structured_outputs", None) is None
    )


class VisibleTokensLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", device: torch.device, is_pin_memory: bool) -> None:
        from vllm.tokenizers.registry import cached_tokenizer_from_config

        model_config = vllm_config.model_config
        tokenizer = cached_tokenizer_from_config(model_config)
        ids = special_token_ids(tokenizer, model_config.get_vocab_size()) if tokenizer is not None else []
        self._init(ids, device)

    def _init(self, ids: Iterable[int], device: torch.device) -> None:
        self.device = device
        self.token_ids = torch.tensor(list(ids), dtype=torch.long, device=device)
        self.rows: set[int] = set()
        self.row_index = torch.empty(0, dtype=torch.long, device=device)

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if not batch_update or self.token_ids.numel() == 0:
            return
        rows = set(self.rows)
        for index in batch_update.removed:
            rows.discard(index)
        for index, params, _, _ in batch_update.added:
            if masks_request(params):
                rows.add(index)
            else:
                rows.discard(index)
        for a, b, direction in batch_update.moved:
            a_in, b_in = a in rows, b in rows
            rows.discard(a)
            rows.discard(b)
            if a_in:
                rows.add(b)
            if b_in and direction == MoveDirectionality.SWAP:
                rows.add(a)
        if rows != self.rows:
            self.rows = rows
            self.row_index = torch.tensor(sorted(rows), dtype=torch.long, device=self.device)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if self.rows:
            logits[self.row_index.unsqueeze(1), self.token_ids.unsqueeze(0)] = float("-inf")
        return logits
