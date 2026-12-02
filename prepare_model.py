"""Cache pinned weights, initialize LoRA and run a disposable CUDA training step."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from poetry_data import IGNORE, encode_sft, grpo_examples, load_sft, verify_data

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text("utf-8"))
ADAPTER = ROOT / "artifacts" / "lora-init"
SEED = 42
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RANK = 32
ALPHA = 64


def snapshot(role, offline=False):
    spec = MODELS[role]
    return Path(snapshot_download(
        spec["repo_id"],
        revision=spec["revision"],
        local_files_only=offline,
        ignore_patterns=["consolidated.safetensors", ".gitattributes"],
        max_workers=3,
    ))


def verify_weights(path, role):
    expected = MODELS[role]["weights_sha256"]
    index = json.loads((path / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(expected):
        raise ValueError(f"Unexpected shards for {role}")
    for name, digest in expected.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {role}/{name}")


def load_model(path, *, quantized=False):
    options = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, use_kernels=False,
        device_map={"": 0}, dtype=torch.bfloat16, **options,
    )


def initial_adapter(base):
    spec = MODELS["base"]
    if not ADAPTER.exists():
        config = LoraConfig(
            task_type="CAUSAL_LM", r=RANK, lora_alpha=ALPHA, lora_dropout=0,
            target_modules=TARGETS, bias="none",
        )
        set_seed(SEED)
        model = get_peft_model(base, config)
        config.base_model_name_or_path = spec["repo_id"]
        config.revision = spec["revision"]
        ADAPTER.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ADAPTER.parent) as temp:
            stage = Path(temp) / "adapter"
            model.save_pretrained(stage, save_embedding_layers=False)
            # PEFT's empty model card contains the machine-specific cache path.
            (stage / "README.md").unlink(missing_ok=True)
            stage.rename(ADAPTER)
        base = model.unload()

    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=True)
    cfg = model.peft_config["default"]
    if (
        cfg.base_model_name_or_path != spec["repo_id"]
        or cfg.revision != spec["revision"]
        or (cfg.r, cfg.lora_alpha, cfg.lora_dropout) != (RANK, ALPHA, 0)
        or set(cfg.target_modules) != set(TARGETS)
    ):
        raise ValueError("Unexpected LoRA configuration in artifacts/lora-init")
    return model


def answer_loss(model, input_ids, attention_mask, labels):
    """Project only positions predicting supervised tokens (including the first and EOS)."""
    targets = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=IGNORE)
    keep = targets != IGNORE
    logits = model(
        input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=keep, use_cache=False,
    ).logits
    return torch.nn.functional.cross_entropy(logits.float(), targets[keep])


def training_step(model, examples, pad_id):
    model.train()
    trainable = []
    factors_b = []
    for name, param in model.named_parameters():
        if param.requires_grad != ("lora_" in name):
            raise ValueError(f"Unexpected trainability: {name}")
        if param.requires_grad:
            trainable.append(param)
        if ".lora_B." in name:
            factors_b.append(param)
    if not factors_b or torch.stack([p.detach().abs().max() for p in factors_b]).max() != 0:
        raise ValueError("Expected a fresh adapter with zero B matrices")

    def pad(key, fill):
        rows = [torch.tensor(row[key]) for row in examples]
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=fill).cuda()

    ids, labels = pad("input_ids", pad_id), pad("labels", IGNORE)
    lengths = torch.tensor([len(row["input_ids"]) for row in examples], device="cuda")
    mask = torch.arange(ids.shape[1], device="cuda") < lengths[:, None]
    optimizer = torch.optim.AdamW(trainable, lr=5e-6, weight_decay=0)
    batch = dict(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    if not loss.isfinite():
        raise ValueError("Non-finite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    if norm <= 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError("Missing LoRA gradients or unexpected base gradients")
    optimizer.step()
    updated = torch.stack([p.detach().abs().max() for p in factors_b])
    if not (torch.isfinite(updated) & (updated > 0)).all():
        raise ValueError("Some LoRA B matrices failed to update")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss_after = model(**batch).loss
    if not loss_after.isfinite():
        raise ValueError("Non-finite loss after the optimizer step")
    return {
        "batch_size": len(examples),
        "loss_before": loss.item(),
        "loss_after": loss_after.item(),
        "grad_norm_before_clipping": norm.item(),
        "updated_lora_b_matrices": len(factors_b),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }


def prepare_base(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    examples, lengths = [], []
    for row in load_sft():
        example = encode_sft(tokenizer, row)
        answer = [t for t in example["labels"] if t != IGNORE]
        if tokenizer.decode(answer[:-1], clean_up_tokenization_spaces=False) != row["poem"]:
            raise ValueError(f'Poem did not survive tokenization: {row["topic"]}')
        examples.append(example)
        lengths.append(len(answer))
    prompts = [row["prompt"] for row in grpo_examples(tokenizer)]
    if not all(p.rstrip().endswith("</think>") for p in prompts):
        raise ValueError("Expected Qwen's closed thinking block")
    prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    base = load_model(path)
    count = base.num_parameters()
    if count > 10_000_000_000:
        raise ValueError("Base model exceeds 10B parameters")
    model = initial_adapter(base)
    # Exercise padding and the longest training example. Only the in-memory adapter changes.
    sample = [examples[lengths.index(n)] for n in (min(lengths), max(lengths))]
    step = training_step(model, sample, tokenizer.pad_token_id)
    with (ADAPTER / "adapter_model.safetensors").open("rb") as stream:
        adapter_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "base_parameters": count,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial_adapter_sha256": adapter_digest,
        "sft_answer_tokens_including_eos": {"min": min(lengths), "max": max(lengths)},
        "max_grpo_prompt_tokens": max(map(len, prompt_ids)),
        "step": step,
    }


@torch.inference_mode()
def check_auxiliary(path, role):
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, fix_mistral_regex=(role == "judge"),
    )
    model = load_model(path, quantized=(role == "judge")).eval()
    message = [{"role": "user", "content": "Оцени рифму «свет — ответ» от 1 до 5. Дай одну цифру."}]
    text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
    batch = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
    logits = model(**batch, use_cache=False).logits[0, -1]
    if not logits.isfinite().all():
        raise ValueError(f"Non-finite logits: {role}")
    return {"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached weights only")
    parser.add_argument("--with-judges", action="store_true", help="Also verify both local evaluators")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("This check requires a CUDA GPU with BF16 support")
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "data": verify_data()}
    roles = MODELS if args.with_judges else ["base"]
    for role in roles:
        path = snapshot(role, offline=args.offline)
        verify_weights(path, role)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        result = prepare_base(path) if role == "base" else check_auxiliary(path, role)
        report[role] = {"revision": MODELS[role]["revision"], **result}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
