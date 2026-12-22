"""Full fine-tune of a small causal LM on (prompt -> target) rows. Runs in the vLLM server venv.

Loss only on target tokens (plus the end-of-turn token). The LM head is applied only at target
positions, so long few-shot prompts cost a forward/backward pass but no full-vocab logits.
Target positions are pushed through the LM head in checkpointed chunks (`loss_chunk`, default 2048):
a batch can hold ~30k target tokens (long IFEval teacher answers), and full-vocab FP32 logits for
all of them at once do not fit in 16 GB (round07 pod run died with CUDA OOM at step ~370).
FP32 master weights, BF16 autocast, AdamW. Checkpoints are saved in BF16 at the configured epochs.

Speed: no host-device sync inside the step (loss/finiteness are read every `log_every` steps), so
the CPU queues kernels ahead of a small, launch-bound model. `gradient_checkpointing: "auto"` probes
the largest batch without checkpointing and keeps it off when activations + optimizer state fit;
the math is identical either way.

Restart: the full training state (FP32 weights, AdamW moments, step, epoch loss sum, RNG) is written
atomically to <out>/resume/state.pt every `resume_every` steps and after every epoch. Re-running the
same command continues from it; the batch plan is a pure function of seed + data, so the run follows
the same trajectory. A state whose data/hyper-parameter fingerprint differs is refused, not reused.
The state is deleted when training finishes.
"""
from __future__ import annotations

import argparse
from array import array
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

# Variable-shape batches fragment the caching allocator (5.5 GiB reserved-but-free at the OOM).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
LOSS_CHUNK = 2048
LOG_EVERY = 50
RESUME_EVERY = 500  # steps; ~10 min for SmolLM2-135M on an RTX 5070 Ti
MEMORY_HEADROOM = 0.85  # share of device memory the no-checkpointing probe may plan to use
# Keys that change speed or bookkeeping but not the optimization trajectory.
NOT_IN_FINGERPRINT = {"gradient_checkpointing", "loss_chunk", "log_every", "resume_every", "save_epochs"}
CRASH_HOOK = "_FIT_TEST_CRASH_AFTER_STEP"  # tests only: exit right after this step, like a killed pod


def log(stream, **values):
    values["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stream.write(json.dumps(values) + "\n")
    stream.flush()
    print(json.dumps(values), flush=True)


def end_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for token in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        value = tokenizer.convert_tokens_to_ids(token)
        if isinstance(value, int) and value != tokenizer.unk_token_id:
            ids.add(value)
    return {i for i in ids if i is not None}


def encode(tokenizer, row, stops):
    """Return (input_ids, number of target tokens at the end) exactly as vLLM would see the prompt."""
    if "messages" in row:
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(row["messages"] + [dict(role="assistant", content=row["target"])],
                                             tokenize=False)
        if not full.startswith(prompt):
            raise ValueError("chat template does not extend the generation prompt")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        suffix_ids = tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]
        cut = next((i + 1 for i, t in enumerate(suffix_ids) if t in stops), None)
        if cut is None:
            raise ValueError("assistant turn has no end-of-turn token")
        suffix_ids = suffix_ids[:cut]
    else:
        prompt_ids = tokenizer(row["prompt"])["input_ids"]  # vLLM /v1/completions default add_special_tokens
        suffix_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if not prompt_ids:
        raise ValueError("empty prompt: the first target token has no position predicting it")
    return prompt_ids + suffix_ids, len(suffix_ids)


def load_sources(spec, tokenizer, max_len):
    stops = end_ids(tokenizer)
    sources = {}
    for name, item in spec.items():
        rows, dropped = [], 0
        with open(item["file"]) as stream:
            for line in stream:
                ids, n_target = encode(tokenizer, json.loads(line), stops)
                if len(ids) > max_len:
                    dropped += 1
                    continue
                rows.append((array("i", ids), n_target))
        sources[name] = dict(rows=rows, fraction=item["fraction"], dropped=dropped,
                             tokens=sum(len(r[0]) for r in rows))
    return sources


def epoch_rows(sources, epoch, seed):
    rng = random.Random(seed * 1000 + epoch)
    chosen = []
    for name in sorted(sources):
        rows, fraction = sources[name]["rows"], sources[name]["fraction"]
        whole, part = int(fraction), fraction - int(fraction)
        chosen += rows * whole
        if part > 0:
            # Rotate through the source across epochs instead of sampling independently.
            order = list(range(len(rows)))
            random.Random(seed).shuffle(order)
            take = int(round(part * len(rows)))
            start = (epoch * take) % max(1, len(rows))
            chosen += [rows[order[(start + i) % len(rows)]] for i in range(take)]
    rng.shuffle(chosen)
    return chosen


def batches(rows, budget, seed):
    rows = sorted(rows, key=lambda r: len(r[0]))
    out, current, longest = [], [], 0
    for row in rows:
        longest_next = max(longest, len(row[0]))
        if current and longest_next * (len(current) + 1) > budget:
            out.append(current)
            current, longest_next = [], len(row[0])
        current.append(row)
        longest = longest_next
    if current:
        out.append(current)
    random.Random(seed).shuffle(out)
    return out


def as_ids(ids, torch):
    if isinstance(ids, array) and ids.itemsize == 4 and len(ids):
        return torch.frombuffer(ids, dtype=torch.int32).long()
    return torch.tensor(list(ids), dtype=torch.long)


def collate(batch, pad_id, torch, device):
    """Padded ids, attention mask, and (row, col, label) of every target: hidden[row, col] predicts label."""
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    rows, cols = [], []
    for i, (ids, n_target) in enumerate(batch):
        n = len(ids)
        if not 0 < n_target < n:
            raise ValueError(f"row needs a non-empty prompt and target, got {n_target} targets in {n} tokens")
        input_ids[i, :n] = as_ids(ids, torch)
        mask[i, :n] = 1
        rows.append(torch.full((n_target,), i, dtype=torch.long))
        cols.append(torch.arange(n - n_target - 1, n - 1, dtype=torch.long))
    rows, cols = torch.cat(rows), torch.cat(cols)
    labels = input_ids[rows, cols + 1]
    pin = device == "cuda"
    move = lambda t: (t.pin_memory() if pin else t).to(device, non_blocking=pin)
    return move(input_ids), move(mask), move(rows), move(cols), move(labels)


def target_loss(lm_head, picked, labels, chunk, torch, logits_scaling=1.0):
    """Mean cross-entropy of lm_head(picked) / logits_scaling vs labels without materializing all logits at once.

    Each chunk is recomputed in backward (non-reentrant checkpoint), so peak memory is one chunk of
    full-vocab logits instead of len(labels) of them. Numerically the same mean as the unchunked loss.
    logits_scaling reproduces what the model's own ForCausalLM.forward does after lm_head (Granite divides by
    config.logits_scaling; models without it use 1).
    """
    from torch.utils.checkpoint import checkpoint

    def piece(hidden, target):
        return torch.nn.functional.cross_entropy(lm_head(hidden).float() / logits_scaling, target, reduction="sum")

    total = None
    for start in range(0, labels.shape[0], chunk):
        part = checkpoint(piece, picked[start:start + chunk], labels[start:start + chunk], use_reentrant=False)
        total = part if total is None else total + part
    return total / labels.shape[0]


def batch_loss(model, tensors, chunk, torch, device):
    input_ids, mask, rows, cols, labels = tensors
    with torch.autocast(device, dtype=torch.bfloat16):
        hidden = model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
        return target_loss(model.lm_head, hidden[rows, cols], labels, chunk, torch,
                           logits_scaling=float(getattr(model.config, "logits_scaling", None) or 1.0))


def largest_batch(plan):
    """The batch with the most padded tokens (activation memory), ties broken by target count."""
    return max((b for p in plan for b in p),
               key=lambda b: (len(b) * max(len(r[0]) for r in b), sum(r[1] for r in b)))


def use_checkpointing(setting, model, plan, pad_id, chunk, torch, device, stream):
    """True/False as configured; "auto" probes one forward/backward of the largest batch without it."""
    if setting != "auto":
        return bool(setting)
    if device != "cuda":
        return False
    total = torch.cuda.get_device_properties(0).total_memory
    optimizer_bytes = 8 * sum(p.numel() for p in model.parameters())  # AdamW moments, FP32, made at step 1
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    peak = None
    try:
        batch_loss(model, collate(largest_batch(plan), pad_id, torch, device), chunk, torch, device).backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    except torch.OutOfMemoryError:
        pass
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    enable = peak is None or peak + optimizer_bytes > MEMORY_HEADROOM * total
    log(stream, event="memory_probe", gradient_checkpointing=enable, device_gib=round(total / 2**30, 2),
        probe_peak_gib=None if peak is None else round(peak / 2**30, 2),
        optimizer_gib=round(optimizer_bytes / 2**30, 2), oom=peak is None)
    return enable


def lr_at(step, total, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = min(1.0, (step - cfg["warmup_steps"]) / max(1, total - cfg["warmup_steps"]))
    floor = cfg["min_lr_ratio"]
    return cfg["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def fingerprint(cfg, model_path, seed, sources):
    """What a resumed run must share with the interrupted one: hyper-parameters, base model, seed and
    the tokenized data (the batch plan is a pure function of these)."""
    digest = hashlib.sha256(json.dumps(dict(cfg={k: v for k, v in cfg.items() if k not in NOT_IN_FINGERPRINT},
                                            model=str(model_path), seed=seed), sort_keys=True).encode())
    for name in sorted(sources):
        digest.update(f"\0{name}\0{sources[name]['fraction']}\0".encode())
        for ids, n_target in sources[name]["rows"]:
            digest.update(n_target.to_bytes(4, "little"))
            digest.update(len(ids).to_bytes(4, "little"))
            digest.update(ids.tobytes())
    return digest.hexdigest()


def save_state(path, torch, **state):
    """Atomic: a pod killed mid-write leaves the previous state intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save(model, tokenizer, torch, target):
    target.mkdir(parents=True, exist_ok=True)
    clone = copy.deepcopy(model).to("cpu", dtype=torch.bfloat16)
    clone.config.use_cache = True
    clone.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    del clone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--spec", required=True, help="JSON {name: {file, fraction}}")
    parser.add_argument("--train-config", required=True, help="JSON hyper-parameters")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads(Path(args.train_config).read_text())
    spec = json.loads(Path(args.spec).read_text())
    chunk = int(cfg.get("loss_chunk", LOSS_CHUNK))
    log_every = int(cfg.get("log_every", LOG_EVERY))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stream = (out / "train-log.jsonl").open("a")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    started = time.monotonic()
    sources = load_sources(spec, tokenizer, cfg["max_len"])
    log(stream, event="data", seconds=round(time.monotonic() - started, 1),
        sources={k: dict(rows=len(v["rows"]), dropped=v["dropped"], tokens=v["tokens"], fraction=v["fraction"])
                 for k, v in sources.items()})
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model.train()
    plan = [batches(epoch_rows(sources, e, args.seed), cfg["token_budget"], args.seed + e) for e in range(cfg["epochs"])]
    total = sum(len(p) for p in plan)
    log(stream, event="plan", steps=total, steps_per_epoch=[len(p) for p in plan],
        tokens_per_epoch=[sum(len(r[0]) for b in p for r in b) for p in plan])
    if use_checkpointing(cfg.get("gradient_checkpointing", True), model, plan, pad_id, chunk, torch, device, stream):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=cfg["weight_decay"]),
                                   dict(params=no_decay, weight_decay=0.0)],
                                  lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")
    resume_every = int(cfg.get("resume_every", RESUME_EVERY))
    state_path = out / "resume" / "state.pt"
    run_fingerprint = fingerprint(cfg, args.model, args.seed, sources)
    step, resumed_epoch_sum = 0, 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        if state["fingerprint"] != run_fingerprint:
            raise RuntimeError(f"{state_path} was written for different data or hyper-parameters; "
                               "delete it to start over")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"].cpu())
        if device == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
        step, resumed_epoch_sum = state["step"], state["epoch_sum"]
        log(stream, event="resumed", step=step, steps=total, path=str(state_path))
        del state

    def checkpoint_state(epoch_sum):
        save_state(state_path, torch, fingerprint=run_fingerprint, step=step, epoch_sum=float(epoch_sum),
                   model=model.state_dict(), optimizer=optimizer.state_dict(), rng_cpu=torch.get_rng_state(),
                   rng_cuda=torch.cuda.get_rng_state_all() if device == "cuda" else None)

    crash_after = int(os.environ.get(CRASH_HOOK, "0"))
    tokens_total = sum(len(r[0]) for p in plan for b in p for r in b)
    tokens_done = sum(len(r[0]) for b in [b for p in plan for b in p][:step] for r in b)
    tokens_at_start, t0 = tokens_done, time.monotonic()
    begin = 0  # global index of the epoch's first step
    for epoch, epoch_batches in enumerate(plan, 1):
        end = begin + len(epoch_batches)
        if step >= end:  # finished before the restart, epoch-end work included (see the save order below)
            begin = end
            continue
        offset = step - begin
        epoch_sum = torch.tensor(resumed_epoch_sum if offset else 0.0, device=device)
        window_sum, window_steps = torch.zeros((), device=device), 0
        for batch in epoch_batches[offset:]:
            tensors = collate(batch, pad_id, torch, device)
            lr = lr_at(step, total, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = batch_loss(model, tensors, chunk, torch, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            detached = loss.detach()
            epoch_sum += detached
            window_sum += detached
            window_steps += 1
            step += 1
            tokens_done += sum(len(r[0]) for r in batch)
            if step % log_every == 0 or step == total:
                mean = window_sum.item() / window_steps  # the only per-window host sync
                if not math.isfinite(mean):
                    raise RuntimeError(f"non-finite loss in steps {step - window_steps + 1}..{step}")
                elapsed = time.monotonic() - t0
                rate = (tokens_done - tokens_at_start) / max(elapsed, 1e-9)
                log(stream, event="step", epoch=epoch, step=step, steps=total, loss=round(mean, 4),
                    grad_norm=round(float(norm), 3), lr=lr, tok_s=round(rate),
                    eta_min=round((tokens_total - tokens_done) / max(rate, 1) / 60, 1))
                window_sum, window_steps = torch.zeros((), device=device), 0
            # Never on an epoch's last step: a state at an epoch boundary must mean "epoch-end work done".
            if resume_every and step % resume_every == 0 and step < end:
                checkpoint_state(epoch_sum.item())
            if crash_after and step == crash_after:
                raise SystemExit(f"{CRASH_HOOK}: simulated kill after step {step}")
        mean_loss = epoch_sum.item() / len(epoch_batches)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"non-finite loss in epoch {epoch}")
        log(stream, event="epoch", epoch=epoch, mean_loss=round(mean_loss, 4),
            minutes=round((time.monotonic() - t0) / 60, 1))
        if epoch in cfg["save_epochs"]:
            target = out / f"ckpt-e{epoch:02d}"
            save(model, tokenizer, torch, target)
            (target / "fit-checkpoint.json").write_text(json.dumps(dict(epoch=epoch, step=step, base=args.model,
                                                                         train_config=cfg, spec=spec)) + "\n")
            log(stream, event="saved", path=str(target))
        if end < total:
            checkpoint_state(0.0)
        begin = end
    shutil.rmtree(state_path.parent, ignore_errors=True)
    log(stream, event="done", minutes=round((time.monotonic() - t0) / 60, 1))


if __name__ == "__main__":
    main()
