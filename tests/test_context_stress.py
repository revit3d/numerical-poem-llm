import unittest

import prosody
from poetry_data import load_sft
from poetry_reward import score_poem


class ContextStressTests(unittest.TestCase):
    def test_price_cannot_borrow_the_stress_of_standing(self):
        end = "Ответом тишина звенит."
        price = ["А сколько он рублей стоит?", end]
        place = ["У самой речки дом стоит.", end]
        a, b = map(prosody.reward_scores, (price, place))
        self.assertEqual(a["rhyme"], 0)
        self.assertGreater(b["rhyme"], 0.8)
        self.assertGreater(b["meter"], a["meter"] + 0.2)
        self.assertEqual(a, prosody.reward_scores(["А сколько он рублей стои́т?", end]))
        self.assertEqual(a, prosody.reward_scores(price))  # no context in the word cache

    def test_opposing_readings(self):
        cases = [
            ("лету", "к лету", "на лету"),
            ("кладу", "к кладу", "я ключ кладу"),
            ("ворот", "за ворот", "у ворот"),
            ("пола", "от пола", "хлопнула пола"),
            ("шага", "ни шага", "два шага"),
            ("мочи", "что есть мочи", "не мочи"),
            ("плачу", "горько плачу", "плачу картой"),
            ("замок", "рыцарский замок", "дверной замок"),
            ("мука", "душевная мука", "пшеничная мука"),
            ("реки", "широкие реки", "от реки"),
            ("окна", "открытые окна", "у окна"),
            ("стоит", "Стоит пять рублей.", "Сколько он стоит у двери?"),
        ]
        for word, first, second in cases:
            for syllable, phrase in enumerate((first, second)):
                with self.subTest(phrase=phrase):
                    reading, = [w.stress for w in prosody._parse_reward(phrase) if w.text == word]
                    self.assertEqual(reading, (syllable,))

    def test_phrase_boundaries_and_grammatical_hints(self):
        for phrase, expected in [
            ("с утра", (1,)), ("в лесу", (1,)), ("на суку", (1,)),
            ("Десять рублей. У двери стоит", (1,)),
            ("Рот пошире. Погасите", (2,)), ("Если вы погасите", (1,)),
        ]:
            with self.subTest(phrase=phrase):
                self.assertEqual(prosody._parse_reward(phrase)[-1].stress, expected)
        self.assertIn(1, prosody._parse_reward("Одно движение руки")[-1].stress)

    def test_unresolved_reading_is_discounted_and_valid_accent_selects_it(self):
        def scan(word):
            return prosody.reward_scores(["Один герой ещё " + word, "Ответом тишина звенит"])

        known, unclear, other = map(scan, ("стои́т", "стоит", "сто́ит"))
        self.assertGreater(known["meter"], unclear["meter"])
        self.assertGreater(unclear["meter"], other["meter"])
        self.assertAlmostEqual(unclear["rhyme"], known["rhyme"] / 2)
        self.assertEqual(other["rhyme"], 0)
        self.assertEqual(scan("сто́и́т"), unclear)
        self.assertEqual(scan("стоит́"), unclear)
        self.assertEqual(prosody.reward_scores(["щюхтяфя́жная"])["coverage"], 0)
        self.assertEqual(prosody.reward_scores(["звёзды"]), prosody.reward_scores(["звёзды́"]))

    def test_help_rhymes_with_away(self):
        lines = ["Дворы. И нечем тут помочь.", "Глядим, как мост уходит прочь."]
        self.assertGreater(prosody.reward_scores(lines)["rhyme"], 0.8)
        self.assertEqual(prosody.score(lines)["rhyme"], 0)

    def test_sft_weak_lines_and_genuine_meter_error(self):
        poems = {r["topic"]: r["poem"] for r in load_sft()}
        for topic in ("Старый ключ", "Дракон у зубного врача", "Утюг", "Сентябрь",
                      "Строгий дед", "Дырявый карман", "Сосновый бор", "Зонт на двоих"):
            with self.subTest(topic=topic):
                result = score_poem(poems[topic], 1, 1)
                self.assertGreater(result["worst_line"], 0.45)
                self.assertGreater(result["rhyme_bonus"], 0)
        poem = poems["Аист"]
        broken = score_poem(poem, 1, 1)
        fixed = score_poem(poem.replace("над краёшком фронтона", "над верхушкою фронтона"), 1, 1)
        self.assertEqual(fixed["rhyme"], broken["rhyme"])
        self.assertGreater(fixed["meter"], broken["meter"] + 0.15)
        self.assertEqual(broken["rhyme_bonus"], 0)
        self.assertGreater(fixed["rhyme_bonus"], 0)
