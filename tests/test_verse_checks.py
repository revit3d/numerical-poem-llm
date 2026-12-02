import unittest

from verse_checks import text_scores


POEM = """Тише, тише, сказки в книжке,
Солнце село за рекой.
Спят на вешалке пальтишки,
И рукав обнял другой.

Дождик в мягких сапогах
Ходит по железной крыше.
Ты на маминых руках
Дышишь тише, тише, тише."""


class VerseChecksTests(unittest.TestCase):
    def test_lullaby_and_whitespace(self):
        full = {"format": 1.0, "novelty": 1.0, "language": 1.0}
        self.assertEqual(text_scores(POEM), full)
        self.assertEqual(text_scores("\n  " + POEM.replace("\n", "  \r\n") + "\n"), full)

    def test_incomplete_poems_still_get_distinct_scores(self):
        lines = POEM.splitlines()
        scores = [text_scores(p)["format"] for p in (
            "\n".join(lines[:2]), "\n".join(lines[:4]), POEM.replace("\n\n", "\n"), POEM
        )]
        self.assertLess(scores[0], 0.1)
        self.assertTrue(0 < scores[0] < scores[1] < scores[2] < scores[3] == 1)
        for p in ("Колыбельная\n\n" + POEM, "# " + POEM, POEM + "\nКонец."):
            self.assertLess(text_scores(p)["format"], 1)

    def test_repeated_lines_are_normalized(self):
        self.assertEqual(text_scores("Я жёлтый лист.\nя ЖЕ́ЛТЫЙ — лист!")["novelty"], 0)
        first = POEM.split("\n\n")[0]
        self.assertEqual(text_scores(first + "\n\n" + first)["novelty"], 0)
        lines = POEM.splitlines()
        lines[-1] = lines[1]
        self.assertLess(text_scores("\n".join(lines))["novelty"], 1)

    def test_distinct_rhyming_endings_do_not_hide_loops(self):
        endings = "свет гром цвет ром слон брак клон рак".split()
        for phrase in ("кот! " * 7, "день и ночь без сна "):
            text = "\n".join(phrase + word for word in endings)
            self.assertEqual(text_scores(text)["novelty"], 0)
        self.assertEqual(text_scores(POEM + " кот, кот-кот, кот, кот, кот")["novelty"], 0)

    def test_anaphora(self):
        text = "Я вижу дождь на синем небе.\nЯ вижу радугу над ним.\nЯ вижу дальние холмы."
        self.assertEqual(text_scores(text)["novelty"], 1)

    def test_unsupported_and_malformed_text(self):
        for p in ("", "\n", "abc 123!", "в к с", "коткоткоткот", "свет" + "!" * 10,
                  POEM + "\n…", "<think>" + POEM, POEM + "\nAnother line"):
            self.assertEqual(text_scores(p)["language"], 0)
        self.assertLess(text_scores(POEM + " extra")["language"], 1)


if __name__ == "__main__":
    unittest.main()
