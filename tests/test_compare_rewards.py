import json
import unittest

from compare_rewards import AUDIT_DIR, ID_FIELDS, compare, load_old, summary, validate_semantics
from poetry_data import load_sft
from poetry_reward import score_poem


class ComparisonTests(unittest.TestCase):
    def test_current_pairs(self):
        semantics = [json.loads(s) for s in (AUDIT_DIR / "semantics.jsonl").read_text("utf-8").splitlines()]
        rows = compare(load_old(), semantics)
        for result in summary(rows):
            kind, new = result["kind"], result["new"]
            if kind in ("nonsense", "long_line", "two_lines"):
                self.assertEqual(new["losses"], result["count"])
            elif kind == "reverse":
                self.assertGreaterEqual(new["losses"], 35)
            elif kind == "wrong_topic":
                self.assertGreaterEqual(new["losses"], 33)
        for r in rows:
            if r["kind"] in ("nonsense", "long_line", "two_lines"):
                self.assertEqual(r["new"]["rhyme_gate"], 0)

    def test_scrambled_words_with_unchanged_meter_and_rhyme(self):
        cases = [json.loads(s) for s in (AUDIT_DIR / "scrambled.jsonl").read_text("utf-8").splitlines()]
        sft = load_sft()
        self.assertEqual(len(cases), 32)
        for original, scrambled in zip(cases[::2], cases[1::2]):
            self.assertEqual(original["kind"], "original")
            self.assertEqual(scrambled["kind"], "scrambled")
            self.assertEqual(original["number"], scrambled["number"])
            self.assertEqual(original["topic"], scrambled["topic"])
            self.assertEqual(original["poem"], sft[original["number"] - 1]["poem"])
            self.assertEqual(score_poem(original["poem"], 1, 1), score_poem(scrambled["poem"], 1, 1))
            clean, bad = [score_poem(r["poem"], r["relevance"], r["coherence"])
                          for r in (original, scrambled)]
            self.assertEqual(bad["rhyme_gate"], 0)
            self.assertLess(bad["reward"], clean["reward"])

    def test_old_pairs(self):
        rows = []
        for case in load_old():
            rows.append({
                **{k: case[k] for k in ID_FIELDS},
                "old": {"reward": case["reward"]},
                "new": {"reward": 0.5},
            })
        results = {(r["split"], r["kind"]): r for r in summary(rows)}
        expected = {
            ("sft", "long_line"): 23, ("sft", "two_lines"): 18,
            ("sft", "reverse"): 8, ("sft", "wrong_topic"): 2,
            ("sft", "nonsense"): 0, ("validation", "nonsense"): 16,
        }
        for key, wins in expected.items():
            self.assertEqual(results[key]["old"]["wins"], wins)
            self.assertEqual(results[key]["new"]["ties"], results[key]["count"])

    def test_case_alignment(self):
        old = load_old()[:2]
        semantics = [{**r, "relevance": 0, "coherence": 1} for r in old]
        validate_semantics(old, semantics)
        for bad in (semantics[:1], semantics[::-1], [semantics[0]] * 2):
            with self.assertRaises(ValueError):
                validate_semantics(old, bad)
        for key, value in (("number", 4.0), ("split", "test"), ("relevance", float("nan")),
                           ("coherence", True), ("coherence", 1.01)):
            with self.assertRaises(ValueError):
                validate_semantics(old, [{**semantics[0], key: value}, semantics[1]])


if __name__ == "__main__":
    unittest.main()
