"""Read the four fixed splits and format Qwen prompts and SFT labels."""
import hashlib
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SPLITS = {"sft.jsonl": 256, "grpo.txt": 1000, "validation.txt": 64, "test.txt": 24}
MAX_COMPLETION_LENGTH = 256
IGNORE = -100


def normalize(text):
    return " ".join(re.findall(r"[а-я0-9]+", text.lower().replace("ё", "е")))


def load_sft():
    return [json.loads(line) for line in (DATA / "sft.jsonl").read_text("utf-8").splitlines()]


def load_topics(split):
    if split not in ("grpo", "validation", "test"):
        raise ValueError(f"Unknown topic split: {split}")
    return (DATA / f"{split}.txt").read_text("utf-8").splitlines()


def verify_data():
    manifest = {}
    for entry in (DATA / "SHA256SUMS").read_text("utf-8").splitlines():
        digest, name = entry.split()
        manifest[name] = digest
    if manifest.keys() != SPLITS.keys():
        raise ValueError("Unexpected data manifest")

    topics_seen, lines_seen = set(), set()
    for name, expected in SPLITS.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        if name == "sft.jsonl":
            rows = load_sft()
            topics = [row["topic"] for row in rows]
            for row in rows:
                stanzas = row["poem"].split("\n\n")
                if len(stanzas) != 2 or any(len(s.split("\n")) != 4 for s in stanzas):
                    raise ValueError(f'Expected two quatrains: {row["topic"]}')
                for stanza in stanzas:
                    for line in stanza.split("\n"):
                        key = normalize(line)
                        if not key or key in lines_seen or line != line.strip():
                            raise ValueError(f"Invalid or repeated verse line: {line}")
                        if re.search(r"[^а-яёА-ЯЁ0-9 .,!?…:;«»—–-]", line):
                            raise ValueError(f"Unexpected character in verse: {line}")
                        lines_seen.add(key)
        else:
            topics = load_topics(Path(name).stem)
        if len(topics) != expected:
            raise ValueError(f"{name}: expected {expected} records, got {len(topics)}")
        for topic in topics:
            key = normalize(topic)
            if not key or key in topics_seen or topic != topic.strip():
                raise ValueError(f"Invalid or repeated topic: {topic}")
            topics_seen.add(key)
    return manifest


def prompt(tokenizer, topic):
    instruction = (
        f"Напиши стихотворение на русском языке на тему «{topic}». "
        "Два четверостишия, разделённые пустой строкой. "
        "Выдержи единый ритм, рифму и доведи мысль до конца. "
        "Дай только текст стихотворения без заголовка."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def grpo_examples(tokenizer):
    return [{"topic": topic, "prompt": prompt(tokenizer, topic)} for topic in load_topics("grpo")]


def encode_sft(tokenizer, row):
    prefix = tokenizer.encode(prompt(tokenizer, row["topic"]), add_special_tokens=False)
    answer = tokenizer.encode(row["poem"], add_special_tokens=False)
    answer.append(tokenizer.eos_token_id)
    if len(answer) > MAX_COMPLETION_LENGTH:
        raise ValueError(f'Poem exceeds token limit: {row["topic"]}')
    return {"input_ids": prefix + answer, "labels": [IGNORE] * len(prefix) + answer}


if __name__ == "__main__":
    from statistics import mean

    import prosody

    verify_data()
    poems = [row["poem"].splitlines() for row in load_sft()]
    report = {"counts": SPLITS}
    for name, scan in (("sft_prosody_mean", prosody.score), ("sft_reward_prosody_mean", prosody.reward_scores)):
        scores = [scan(lines) for lines in poems]
        report[name] = {k: round(mean(row[k] for row in scores), 4) for k in scores[0]}
    print(json.dumps(report, indent=2))
