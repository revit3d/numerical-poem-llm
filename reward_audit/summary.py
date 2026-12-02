"""Summarize a scored JSONL file offline. Run with python -m reward_audit.summary PATH."""
import argparse
import json
from pathlib import Path
from statistics import mean


EPS = 1e-8


def group_rows(rows):
    splits = {}
    for row in rows:
        split, number, kind = row["split"], row["number"], row["kind"]
        group = splits.setdefault(split, {}).setdefault(number, {})
        if kind in group:
            raise ValueError(f"Duplicate record {split}/{number}/{kind}")
        if not 0 <= row["reward"] <= 1 or not 0 <= row["rhyme_bonus"] <= 1:
            raise ValueError(f"Invalid score for {split}/{number}/{kind}")
        group[kind] = row
    if not splits:
        raise ValueError("No scored records")
    for split, groups in splits.items():
        kinds = set(next(iter(groups.values())))
        for number, group in groups.items():
            if split != "base" and "original" not in group:
                raise ValueError(f"Missing original for {split}/{number}")
            if set(group) != kinds:
                raise ValueError(f"Inconsistent set of variants for {split}/{number}")
    return splits


def print_pairs(split, groups):
    for kind in next(iter(groups.values())):
        rows = [group[kind] for group in groups.values()]
        reward = mean(r["reward"] for r in rows)
        bonus = sum(r["rhyme_bonus"] > 0 for r in rows)
        counts = ["-"] * 5
        if kind != "original":
            delta = [g["original"]["reward"] - g[kind]["reward"] for g in groups.values()]
            counts = [
                sum(d > EPS for d in delta), sum(abs(d) <= EPS for d in delta),
                sum(d < -EPS for d in delta), sum(d > 0.01 for d in delta),
                f"{mean(map(abs, delta)):.6f}",
            ]
        print(split, kind, len(rows), *counts, f"{reward:.6f}", bonus, sep="\t")


def print_base(groups):
    rows = [r for g in groups.values() for r in g.values()]
    print(f"base responses={len(rows)} groups={len(groups)}")
    for key in ("reward", "meter", "rhyme", "relevance", "coherence", "format", "novelty"):
        print(f"mean_{key}={mean(r[key] for r in rows):.6f}")
    print("correct_format", sum(r["format"] == 1 for r in rows))
    print("with_rhyme_bonus", sum(r["rhyme_bonus"] > 0 for r in rows))
    print("zero_reward", sum(r["reward"] == 0 for r in rows))
    print("zero_spread_groups", sum(
        len({r["reward"] for r in g.values()}) == 1 for g in groups.values()
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as f:
        splits = group_rows(map(json.loads, f))
    if any(split != "base" for split in splits):
        print("delta = original reward - variant reward. Tie tolerance = 1e-8.")
        print("split\tkind\tn\torig>\tties\torig<\tdelta>0.01\tmean_abs_delta\tmean_reward\twith_bonus")
    for split, groups in splits.items():
        if split == "base":
            print_base(groups)
        else:
            print_pairs(split, groups)


if __name__ == "__main__":
    main()
