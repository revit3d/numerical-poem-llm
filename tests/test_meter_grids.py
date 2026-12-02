import unittest

import prosody


# Lermontov, three-foot trochee with alternating feminine and masculine endings.
MOUNTAIN_PEAKS = [
    "Горные вершины",
    "Спят во тьме ночной;",
    "Тихие долины",
    "Полны свежей мглой;",
    "",
    "Не пылит дорога,",
    "Не дрожат листы…",
    "Подожди немного,",
    "Отдохнёшь и ты.",
]


class MeterGridTests(unittest.TestCase):
    def test_three_foot_trochee_and_shifted_stress(self):
        clean = prosody.reward_scores(MOUNTAIN_PEAKS)
        # Same six syllables and rhyme word, first stress moves from 1 to 2.
        damaged = prosody.reward_scores(["Холмы и вершины", *MOUNTAIN_PEAKS[1:]])
        self.assertGreater(clean["meter"], 0.85)
        self.assertGreater(clean["rhyme"], 0.65)
        self.assertEqual(damaged["rhyme"], clean["rhyme"])
        self.assertLess(damaged["meter"], clean["meter"] - 0.05)
        self.assertAlmostEqual(prosody.score(MOUNTAIN_PEAKS)["meter"], 0.51694, places=4)

    def test_other_new_foot_counts(self):
        lines = {
            "3-foot iamb": "Летит ночной туман",
            "6-foot iamb": "Вдали горит маяк, шумит морской прибой",
            "6-foot trochee": "Снова ветер гонит тучи мимо сада",
            "5-foot dactyl": "Радуга тянется лентой над сонною речкой",
            "5-foot amphibrach": "Берёзы кивали, качались, шептались о лете",
            "5-foot anapaest": "На заре на траве серебром застывает роса",
        }
        for meter, line in lines.items():
            with self.subTest(meter=meter):
                self.assertGreater(prosody.reward_scores([line])["meter"], 0.9)

    def test_short_lists_cannot_earn_the_rhyme_bonus(self):
        lines = ["лес дым мир дождь " + end for end in ("свет", "цвет", "гром", "ром")]
        score = prosody.reward_scores(lines)
        self.assertGreater(score["rhyme"], 0.8)
        self.assertLess(score["meter"], 0.6)
