"""Profile disposable TRL updates with fixed rollout lengths and the poetry reward."""
import argparse
import json
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

import prosody
from poetry_data import grpo_examples, verify_data
from poetry_reward import make_reward
from prepare_model import ADAPTER, initial_adapter, load_model, snapshot
from reward_judge import SemanticJudge


def now():
    torch.cuda.synchronize()
    return perf_counter()


class Timing(TrainerCallback):
    def __init__(self):
        self.steps = []

    def on_step_begin(self, args, state, control, **kwargs):
        self.start = now()
        self.generation = self.reward = 0.0
        self.lengths = []
        self.scores = []

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = now() - self.start
        self.steps.append({
            "seconds": round(elapsed, 3),
            "generation": round(self.generation, 3),
            "reward_seconds": round(self.reward, 3),
            "mean_reward": sum(self.scores) / len(self.scores),
            "count": len(self.lengths),
            "min_length": min(self.lengths),
            "max_length": max(self.lengths),
        })


def benchmark(args, directory):
    timer = Timing()
    base = snapshot("base", offline=True)
    reward_path = snapshot("reward", offline=True)
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left", local_files_only=True)
    judge_tok = AutoTokenizer.from_pretrained(reward_path, padding_side="left", local_files_only=True)
    judge = load_model(reward_path).eval().requires_grad_(False)
    semantic = SemanticJudge(judge, judge_tok)
    model = initial_adapter(load_model(base))
    # Exercise long prompts and the full KV cache without using held-out topics.
    rows = sorted(grpo_examples(tokenizer), key=lambda r: len(tokenizer.encode(r["prompt"])))
    dataset = Dataset.from_list(rows[-128:])

    class TimedTrainer(GRPOTrainer):
        def _generate(self, *a, **kw):
            start = now()
            result = super()._generate(*a, **kw)
            timer.generation += now() - start
            return result

    @torch.no_grad()
    def proxy_reward(completions, topic):
        # Reproduce the original speed measurements.
        values = []
        for pos in range(0, len(completions), 8):
            texts = []
            for subject, poem in zip(topic[pos:pos+8], completions[pos:pos+8]):
                q = f"Оцени связность и раскрытие темы «{subject}» одной цифрой от 0 до 4.\n\n{poem}"
                texts.append(judge_tok.apply_chat_template(
                    [{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False,
                ))
            inputs = judge_tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            logits = judge(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, semantic.digits]
            points = (logits.float().softmax(-1) * torch.arange(5, device="cuda")).sum(-1) / 4
            for score, poem in zip(points.tolist(), completions[pos:pos+8]):
                metrics = prosody.score(poem.splitlines())
                values.append((metrics["meter"] + metrics["rhyme"] + score) / 3)
        return values

    reward = proxy_reward if args.legacy_reward else make_reward(semantic)

    def timed_reward(completions, topic, completion_ids, **kwargs):
        start = now()
        values = reward(completions, topic)
        timer.reward += now() - start
        timer.lengths.extend(map(len, completion_ids))
        timer.scores.extend(values)
        return values

    config = GRPOConfig(
        output_dir=directory, per_device_train_batch_size=args.microbatch,
        gradient_accumulation_steps=args.effective // args.microbatch,
        generation_batch_size=args.rollout, num_generations=8, max_completion_length=args.length,
        generation_kwargs={"min_new_tokens": args.length}, mask_truncated_completions=False,
        beta=0.02, loss_type="grpo", learning_rate=5e-6, lr_scheduler_type="constant",
        activation_checkpointing=False, bf16=True, max_steps=1 + args.steps, seed=42,
        save_strategy="no", logging_strategy="no", report_to="none", disable_tqdm=True,
    )
    trainer = TimedTrainer(
        model=model, args=config, train_dataset=dataset, reward_funcs=timed_reward,
        processing_class=tokenizer, callbacks=[timer],
    )
    trainer.train()
    steps = timer.steps[1:]
    if len(steps) != args.steps or any(
        s["count"] != args.effective or s["min_length"] != args.length or s["max_length"] != args.length
        for s in steps
    ):
        raise RuntimeError(f"Unexpected generation counts or lengths: {steps}")
    elapsed = median(s["seconds"] for s in steps)
    return {"status": "ok", "times": steps, "samples_per_second": round(args.effective / elapsed, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective", type=int, default=32)
    parser.add_argument("--rollout", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--legacy-reward", action="store_true", help="Use the original benchmark formula")
    args = parser.parse_args()
    if (min(args.microbatch, args.effective, args.rollout, args.length, args.steps) < 1
            or args.rollout % 8 or args.effective % args.rollout
            or args.rollout % args.microbatch):
        parser.error("Rollout must be divisible by 8 and microbatch, and divide effective batch")
    if not ADAPTER.is_dir():
        parser.error("Run prepare_model.py first")
    row = {"device": torch.cuda.get_device_name(), "data_sha256": verify_data()["grpo.txt"], **vars(args)}
    with TemporaryDirectory() as directory:
        try:
            row.update(benchmark(args, directory))
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom"
    reserved = torch.cuda.max_memory_reserved()
    free, _ = torch.cuda.mem_get_info()
    row.update(
        peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        peak_reserved_gib=round(reserved / 2**30, 3),
        estimated_headroom_gib=round((free + torch.cuda.memory_reserved() - reserved) / 2**30, 3),
    )
    print(json.dumps(row))


if __name__ == "__main__":
    main()
