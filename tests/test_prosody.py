import unittest

import prosody


TROCHEE = [
    "Буря мглою небо кроет,",
    "Вихри снежные крутя;",
    "То, как зверь, она завоет,",
    "То заплачет, как дитя.",
]

IAMB = [
    "Белеет парус одинокой",
    "В тумане моря голубом!..",
    "Что ищет он в стране далекой?",
    "Что кинул он в краю родном?..",
]


class ProsodyTests(unittest.TestCase):
    def test_consistent_meter(self):
        for stanza in (IAMB, TROCHEE):
            result = prosody.score(stanza)
            self.assertGreater(result["meter"], 0.9)
            self.assertGreater(result["rhyme"], 0.8)
        self.assertLess(prosody.score(IAMB + TROCHEE)["meter"], 0.85)

    def test_identical_lengths_and_rhymes_but_moved_stress(self):
        altered = ["Гроза волной холмы кроет,", *TROCHEE[1:]]
        count = lambda line: sum(c in prosody.VOWELS for c in line.lower())
        self.assertEqual(count(TROCHEE[0]), count(altered[0]))
        good = prosody.score(TROCHEE)
        bad = prosody.score(altered)
        self.assertEqual(good["rhyme"], bad["rhyme"])
        self.assertGreater(good["meter"], bad["meter"] + 0.15)

    def test_scheme(self):
        for permutation in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)):
            self.assertGreater(prosody.score([IAMB[i] for i in permutation])["rhyme"], 0.8)

    def test_identical_endings(self):
        self.assertEqual(prosody.score(["Огонёк!", "огонек"])["rhyme"], 0)
        self.assertLessEqual(prosody.score(["звук", "подруг"] * 2)["rhyme"], 0.5)

    def test_phonetic_rhyme(self):
        for pair in (["подруг", "звук"], ["стол", "орел"]):
            self.assertGreaterEqual(prosody.score(pair)["rhyme"], 0.8)
        self.assertEqual(prosody.score(["дороги", "подруги"])["rhyme"], 0)

    def test_readings(self):
        self.assertEqual(prosody._word("окна").stress, (0, 1))
        self.assertEqual(prosody._word("звёзды").stress, (0,))
        self.assertEqual(prosody.score(["дорога"]), prosody.score(["до́рога"]))

    def test_missing_stress(self):
        result = prosody.score(["щюхтяфяжная", "кюхтяфяжная"])
        self.assertEqual(result["coverage"], 0)
        self.assertEqual(result["rhyme"], 0)
        self.assertLess(result["meter"], 0.5)

    def test_missing_words_and_incomplete_stanzas(self):
        for lines in ([], [""], ["abc", "в", "123"]):
            self.assertEqual(prosody.score(lines), dict(coverage=0, rhyme=0, meter=0))
        for size in range(1, 9):
            for value in prosody.score((TROCHEE + IAMB)[:size]).values():
                self.assertTrue(0 <= value <= 1)


if __name__ == "__main__":
    unittest.main()
