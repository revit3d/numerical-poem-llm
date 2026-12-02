"""Time CUDA LoRA updates on the same resident SFT batch. Print JSONL."""
import argparse
import gc
import json
from statistics import median
from time import perf_counter

import torch
from transformers import AutoTokenizer

from poetry_data import IGNORE, encode_sft, load_sft, verify_data
from prepare_model import ADAPTER, answer_loss, initial_adapter, load_model, snapshot


def choose_batch(tokenizer, count):
    examples = [encode_sft(tokenizer, row) for row in load_sft()]
    examples.sort(key=lambda row: len(row["input_ids"]))
    # Sample evenly by length, including both extremes. Pad once for every size.
    if not 2 <= count <= len(examples):
        raise ValueError("Effective batch must contain between 2 and 256 examples")
    rows = [examples[i * (len(examples) - 1) // (count - 1)] for i in range(count)]

    def pad(key, value):
        tensors = [torch.tensor(row[key]) for row in rows]
        return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=value)

    ids = pad("input_ids", tokenizer.pad_token_id)
    lengths = torch.tensor([len(row["input_ids"]) for row in rows])
    mask = torch.arange(ids.shape[1]) < lengths[:, None]
    labels = pad("labels", IGNORE)
    tokens = (labels[:, 1:] != IGNORE).sum(dim=1).tolist()
    return dict(input_ids=ids.cuda(), labels=labels.cuda(), attention_mask=mask.cuda()), tokens


def measure(path, batch, tokens, size, warmup, steps, answer_only):
    model = initial_adapter(load_model(path)).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-6, weight_decay=0)
    microbatches = []
    for start in range(0, len(tokens), size):
        part = slice(start, start + size)
        weight = sum(tokens[part]) / sum(tokens)
        microbatches.append(({k: v[part] for k, v in batch.items()}, weight))

    durations = []
    for step in range(warmup + steps):
        torch.cuda.synchronize()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for inputs, weight in microbatches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if answer_only:
                    loss = answer_loss(model, **inputs)
                else:
                    loss = model(**inputs, use_cache=False).loss
            (loss * weight).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= warmup:
            durations.append(perf_counter() - start)
    elapsed = median(durations)
    return {
        "status": "ok",
        "step_seconds": [round(s, 4) for s in durations],
        "median_seconds": round(elapsed, 4),
        "samples_per_second": round(len(tokens) / elapsed, 2),
        "answer_tokens_per_second": round(sum(tokens) / elapsed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--answer-only", action="store_true", help="Project only supervised positions")
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1 or any(n < 1 or n > args.effective_batch for n in args.sizes):
        parser.error("Use positive step counts and sizes within the effective batch")
    if not ADAPTER.is_dir():
        parser.error("Run prepare_model.py first")
    manifest = verify_data()
    path = snapshot("base", offline=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    batch, tokens = choose_batch(tokenizer, args.effective_batch)
    for size in args.sizes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = {
            "device": torch.cuda.get_device_name(),
            "sft_sha256": manifest["sft.jsonl"],
            "effective_batch": len(tokens),
            "answer_only": args.answer_only,
            "microbatch": size,
            "accumulation": (len(tokens) + size - 1) // size,
            "padded_length": batch["input_ids"].size(1),
            "answer_tokens": sum(tokens),
            "warmup": args.warmup,
        }
        try:
            row.update(measure(path, batch, tokens, size, args.warmup, args.steps, args.answer_only))
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom"
        reserved = torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        # Estimate peak headroom assuming constant memory use outside PyTorch.
        row.update(
            total_gib=round(total / 2**30, 3),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
            peak_reserved_gib=round(reserved / 2**30, 3),
            estimated_headroom_gib=round((free + torch.cuda.memory_reserved() - reserved) / 2**30, 3),
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
