"""Structural and repetition checks for the Russian two-quatrain prompt."""
import re
import unicodedata
from itertools import groupby


_WORD = re.compile(r"[а-я]+")
_VOWEL = re.compile(r"[аеиоуыэюя]")
_STUTTER = re.compile(r"([а-я]{1,8})\1{3,}")
_PUNCTUATION = set(".,!?…:;«»„“”\"'()—–-")


def _limit(value, allowed, rejected):
    """Full credit up to allowed, then decay linearly to zero at rejected."""
    return max(0.0, min(1.0, (rejected - value) / (rejected - allowed)))


def _duplicate_share(items):
    return 1 - len(set(items)) / len(items) if items else 0.0


def _novelty(rows, words):
    # Count repeated phrases across line breaks, too. Tolerate anaphora,
    # common prepositions and brief runs such as «тише, тише, тише».
    trigrams = list(zip(words, words[1:], words[2:]))
    longest_run = max(sum(1 for _ in run) for _, run in groupby(words))
    return min(
        _limit(_duplicate_share(rows), 0, 0.5),
        _limit(_duplicate_share(words), 0.30, 0.65),
        _limit(_duplicate_share(trigrams), 0.05, 0.35),
        _limit(longest_run, 3, 6),
    )


def _language(text, rows, words):
    # A script/character check only. Semantic quality needs a separate judge.
    if any(not any(_VOWEL.search(w) for w in row) for row in rows):
        return 0.0
    if re.search(r"<[^>\n]+>|```", text):
        return 0.0
    valid = sum(len(w) for w in words if (
        (_VOWEL.search(w) or w in {"б", "в", "ж", "к", "с"}) and not _STUTTER.search(w)
    ))
    chars = sum(not c.isspace() for c in text)
    punctuation = sum(c in _PUNCTUATION for c in text)
    invalid_share = 1 - valid / (chars - punctuation)
    return min(_limit(invalid_share, 0, 0.5), _limit(punctuation / chars, 0.2, 0.5))


def text_scores(poem: str) -> dict[str, float]:
    """Return format, within-poem novelty and Russian script scores in [0, 1]."""
    text = unicodedata.normalize("NFC", poem).lower().replace("ё", "е").replace("\u0301", "")
    lines = [line.strip() for line in text.splitlines()]
    shape = [sum(1 for _ in group) for nonblank, group in groupby(lines, bool) if nonblank]
    rows = [tuple(_WORD.findall(line)) for line in lines if line]
    words = [word for row in rows for word in row]
    if not words:
        return {"format": 0.0, "novelty": 0.0, "language": 0.0}
    n = len(rows)
    form = 1.0 if shape == [4, 4] else 0.85 * (min(n, 8) / max(n, 8)) ** 2
    # Explicit headings and a standalone title before other stanzas.
    if (len(shape) > 1 and shape[0] == 1) or re.match(
        r"(?:#|\*\*|(?:тема|название|заголовок)\s*:)", text.lstrip()
    ):
        form *= 0.5
    return {"format": form, "novelty": _novelty(rows, words), "language": _language(text, rows, words)}
