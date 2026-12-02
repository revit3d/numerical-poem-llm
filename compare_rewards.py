"""Compare old and current GRPO rewards offline on the frozen 248 audit cases."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

AUDIT_DIR = Path(__file__).resolve().parent / "reward_audit"
OLD_SHA256 = "b1bf0d3ca841e13cfe53e8becbd57f1433c6731645fa1cbca6c192e6f800c2ef"
BASELINES = {"sft": "original", "validation": "base"}
ID_FIELDS = ("split", "number", "kind")
TIE_TOLERANCE = 1e-8


def load_old():
    """Read the original texts, judge outputs and rewards in their recorded order."""
    data = (AUDIT_DIR / "old.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != OLD_SHA256:
        raise ValueError("SHA-256 mismatch for reward_audit/old.jsonl")
    rows = [json.loads(line) for line in data.splitlines()]
    if [r["split"] for r in rows] != ["sft"] * 216 + ["validation"] * 32:
        raise ValueError("Expected 216 SFT and 32 validation cases")
    return rows


def validate_semantics(old, semantics):
    if len(old) != len(semantics):
        raise ValueError(f"Expected {len(old)} judge outputs, got {len(semantics)}")
    for i, (source, judged) in enumerate(zip(old, semantics), 1):
        if (not isinstance(judged, dict)
                or type(judged.get("number")) is not int
                or any(judged.get(key) != source[key] for key in ID_FIELDS)):
            raise ValueError(f"Judge output does not match audit case on line {i}")
        for key in ("relevance", "coherence"):
            value = judged.get(key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {key} on line {i}")


def compare(old, semantics):
    from poetry_reward import score_poem

    validate_semantics(old, semantics)
    rows = []
    for source, judged in zip(old, semantics):
        scores = score_poem(source["poem"], judged["relevance"], judged["coherence"])
        if not 0 <= scores["reward"] <= 1:
            raise ValueError(f"Invalid new reward for {source['topic']}")
        rows.append({
            **{key: source[key] for key in ID_FIELDS},
            "old": {key: value for key, value in source.items()
                    if key not in (*ID_FIELDS, "topic", "poem")},
            "new": scores,
        })
    return rows


def summary(rows):
    """Pair each variant with the original example of the same split and number."""
    groups = defaultdict(list)
    baseline = {}
    for row in rows:
        split, number, kind = (row[k] for k in ID_FIELDS)
        groups[split, kind].append(row)
        if kind == BASELINES[split]:
            baseline[split, number] = row
    for (split, kind), cases in groups.items():
        result = {"split": split, "kind": kind, "count": len(cases)}
        for version in ("old", "new"):
            values = [row[version]["reward"] for row in cases]
            delta = [v - baseline[split, row["number"]][version]["reward"]
                     for v, row in zip(values, cases)]
            wins = sum(d > TIE_TOLERANCE for d in delta)
            losses = sum(d < -TIE_TOLERANCE for d in delta)
            result[version] = {
                "mean": mean(values), "wins": wins, "ties": len(delta) - wins - losses,
                "losses": losses,
            }
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantics", type=Path, default=AUDIT_DIR / "semantics.jsonl",
                        help="Cached judge outputs in audit order")
    parser.add_argument("--output", type=Path, help="Write per-case scores to a new JSONL file")
    args = parser.parse_args()
    semantics = [json.loads(line) for line in args.semantics.read_text("utf-8").splitlines()]
    rows = compare(load_old(), semantics)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=out)

    print("W/T/L = variant wins/ties/losses against the matching original (SFT) or base (validation).")
    print("split       kind          n   old mean    W/T/L   new mean    W/T/L")
    for row in summary(rows):
        split, kind = row["split"], row["kind"]
        line = f"{split:<12}{kind:<13}{row['count']:>2}"
        for version in ("old", "new"):
            m = row[version]
            counts = "-" if kind == BASELINES[split] else f"{m['wins']}/{m['ties']}/{m['losses']}"
            line += f" {m['mean']:>10.4f} {counts:>8}"
        print(line)


if __name__ == "__main__":
    main()
