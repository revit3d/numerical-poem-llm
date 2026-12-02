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


class RewardProsodyTests(unittest.TestCase):
    def test_shared_grid_and_weak_line(self):
        clean = TROCHEE * 2
        bad = ["Гроза волной холмы кроет,", *clean[1:]]
        good_score = prosody.reward_scores(clean)
        bad_score = prosody.reward_scores(bad)
        self.assertGreater(good_score["meter"], 0.90)
        self.assertGreater(prosody.reward_scores(IAMB)["meter"], 0.90)
        self.assertEqual(bad_score["rhyme"], good_score["rhyme"])
        self.assertLess(bad_score["meter"], 0.60)
        self.assertLess(bad_score["worst_line"], bad_score["meter"])
        self.assertGreater(bad_score["mean_meter"], bad_score["meter"] + 0.20)
        self.assertLess(prosody.reward_scores(IAMB + TROCHEE)["meter"], 0.60)

    def test_one_long_line_cannot_hide_in_the_mean(self):
        clean = IAMB * 2
        bad = ["Заканчивался вечер, и мне казалось, что " + clean[0], *clean[1:]]
        result = prosody.reward_scores(bad)
        self.assertEqual(result["rhyme"], prosody.reward_scores(clean)["rhyme"])
        self.assertLess(result["meter"], 0.50)
        self.assertGreater(prosody.score(bad)["meter"], 0.80)

    def test_strings_of_monosyllables(self):
        lines = ["лес дым мир дождь дом сон мяч " + w
                 for w in "свет гром цвет ром слон брак клон рак".split()]
        self.assertEqual(prosody.score(lines)["meter"], 1.0)
        result = prosody.reward_scores(lines)
        self.assertEqual(result["rhyme"], 1.0)
        self.assertLess(result["meter"], 0.50)

    def test_reading_corrections_leave_old_scores_unchanged(self):
        for a, b in [("старик", "крик"), ("нож", "найдёшь"), ("подсобить", "допить")]:
            with self.subTest(pair=(a, b)):
                self.assertGreater(prosody.reward_scores([a, b])["rhyme"], 0.7)
                self.assertEqual(prosody.score([a, b])["rhyme"], 0)

    def test_empty_and_unknown_words(self):
        for lines in ([], [""], ["abc", "к", "55"]):
            self.assertEqual(prosody.reward_scores(lines),
                             dict(coverage=0, rhyme=0, meter=0, worst_line=0, mean_meter=0))
        unknown = prosody.reward_scores(["щюхтяфяжная", "кюхтяфяжная"])
        self.assertEqual(unknown["coverage"], 0)
        self.assertLess(unknown["meter"], 0.5)


if __name__ == "__main__":
    unittest.main()
