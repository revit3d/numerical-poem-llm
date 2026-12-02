import unittest

from compare_rewards import AUDIT_DIR, load_old
from reward_audit.evaluate import controls, manual, read, split_ids, syllables


class RewardControlTests(unittest.TestCase):
    def test_partitions_disjoint_from_prior_calibration(self):
        old = {r["number"] for r in load_old() if r["split"] == "sft"}
        old.update(r["number"] for r in read(AUDIT_DIR / "scrambled.jsonl"))
        ids = split_ids()
        self.assertEqual([len(old), len(ids["dev"]), len(ids["check"])], [52, 48, 156])
        self.assertEqual(old.union(*ids.values()), set(range(1, 257)))
        cases = list(controls("check"))
        self.assertEqual(len(cases), 156 * 8)
        self.assertEqual(len({(r["number"], r["kind"]) for r in cases}), len(cases))

    def test_targeted_edits(self):
        rows = list(manual())
        self.assertEqual(len(rows), 60)
        for clean, damaged in zip(rows[::2], rows[1::2]):
            a = clean["poem"].splitlines()
            b = damaged["poem"].splitlines()
            self.assertEqual(len(a), 9)
            self.assertEqual(a[4], "")
            self.assertEqual(list(map(syllables, a)), list(map(syllables, b)))
            edits = [(x, y) for x, y in zip(a, b) if x != y]
            self.assertEqual(len(edits), 1)
            x, y = edits[0]
            if clean["split"] != "rhyme":
                self.assertEqual(x.split()[-1], y.split()[-1])
