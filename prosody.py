"""Russian meter and rhyme. See README.md for dictionary sources and limitations."""
from __future__ import annotations

import gzip
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent / "resources" / "stress"
VOWELS = frozenset("аеёиоуыэюя")
WEAK = set("а и но да на за из от во ко со для о об у по до при под над без не ни же бы ли".split())
# Extra readings in addition to the majority reading in the lexicon.
EXTRA = {"замок": (2, 4), "мука": (2, 4), "плачу": (3, 5),
         "пустыни": (2, 5), "стоит": (3, 4), "дорога": (4, 6), "уже": (1, 3),
         "виденье": (2, 4), "видение": (2, 4), "видения": (2, 4)}
SCHEMES = (((0, 2), (1, 3)), ((0, 1), (2, 3)), ((0, 3), (1, 2)))
# Period, zero-based position of first beat, number of feet.
GRIDS = ([(2, phase, feet) for feet in (4, 5) for phase in (1, 0)]
         + [(3, phase, feet) for feet in (3, 4) for phase in range(3)])
# GRPO-only corrections, in zero-based syllables. Keep both readings of
# homographs: за́мер / заме́р, по́том / пото́м, Ва́ли / вали́.
REWARD_STRESS = {"старик": (1,), "глядя": (0,), "подсобить": (2,),
                 "замер": (0, 1), "потом": (0, 1), "вали": (0, 1)}


@lru_cache(maxsize=1)
def _tables():
    def read_gz(name):
        with gzip.open(ROOT / name, "rt", encoding="utf-8") as stream:
            return {w: int(i.split(",")[0]) for w, i in (row.split("\t") for row in stream)}

    extra = EXTRA.copy()
    for name in ("ru-class-a.tsv", "ru-locative.tsv"):
        with (ROOT / name).open(encoding="utf-8") as stream:
            next(stream)
            for row in stream:
                word, *indices = row.split("\t")
                extra[word] = extra.get(word, ()) + tuple(map(int, indices))
    yo = read_gz("ru-yo-dict.gz")
    yo.update({"еще": 3, "звезды": 3, "слезы": 3, "грезы": 3})
    return read_gz("ru-stress-dict.gz"), yo, extra


class Word(NamedTuple):
    text: str
    vowels: tuple[int, ...]  # character offsets, zero-based
    stress: tuple[int, ...]  # syllable offsets, zero-based
    yo: int                  # optional restored ё, character offset


@lru_cache(maxsize=65536)
def _word(text: str) -> Word:
    vowels = tuple(i for i, c in enumerate(text) if c in VOWELS)
    lex, yo, extra = _tables()
    y = yo.get(text, 0) - 1
    if len(vowels) == 1:
        stress = (0,)
    elif "ё" in text:
        stress = (vowels.index(text.index("ё")),)
    else:
        positions = {lex.get(text), y + 1, *extra.get(text, ())}
        stress = tuple(j for j, i in enumerate(vowels) if i + 1 in positions)
    return Word(text, vowels, stress, y)


def _parse(line: str) -> list[Word]:
    tokens = re.findall("[а-яё]+", line.lower().replace("\u0301", ""))
    return [word for t in tokens if (word := _word(t)).vowels]


def _scan(words, step, phase, feet, *, reward=False):
    """Return fit and the stress reading selected for the last word."""
    if not words:
        return 0.0, None
    target = phase + step * (feet - 1)
    cost, offset, hits = 0.0, 0, 0
    offbeat_monos = 0
    end = None
    for index, word in enumerate(words):
        n = len(word.vowels)
        last = index == len(words) - 1
        if not word.stress:
            cost += 0.42 + 0.06 * n
            if last:
                cost += 0.23 * abs(offset + n - 1 - target)
        else:
            def penalty(s):
                misplaced = (offset + s - phase) % step != 0
                p = 0.48 * misplaced if n > 1 else 0.0
                if last:
                    p += 0.23 * abs(offset + s - target)
                    p += 0.20 * max(0, n - s - 2)
                    if word.text in WEAK:
                        p += 0.5
                return p

            stress = min(word.stress, key=penalty)
            cost += penalty(stress) + 0.04 * (len(word.stress) > 1)
            if word.text not in WEAK and (offset + stress - phase) % step == 0:
                hits += 1
            elif reward and n == 1 and word.text not in WEAK:
                offbeat_monos += 1
            if last:
                end = (word, stress)
        offset += n
    cost += 0.17 * max(0, feet - 1 - hits)  # allow a pyrrhic
    if reward:
        # Allow one extra accent, but penalize strings of accented monosyllables.
        cost += 0.32 * max(0, offbeat_monos - 1)
        # Syllable count is reliable even when lexical stress is unknown.
        # Permit a stressed ending or one unstressed syllable after the last beat.
        cost += 0.20 * max(0, target + 1 - offset, offset - target - 2)
    return math.exp(-cost), end


DEVOICE = dict(zip("бвгджз", "пфктшс"))
VOWEL_SOUND = str.maketrans("яеёюы", "аэоуи")


def _tail(word, stress):
    idx = word.vowels[stress]
    text = word.text
    start = "ё" if idx == word.yo else text[idx]
    tail = start.translate(VOWEL_SOUND)
    rest = text[idx + 1:].replace("ться", "ца").replace("тся", "ца")
    for c in rest:
        if c in VOWELS:
            tail += "а" if c in "аоя" else "у" if c in "ую" else "и"
        else:
            tail += c
    pos = len(tail) - 1 - int(tail.endswith("ь"))
    if tail[pos] in DEVOICE:
        tail = tail[:pos] + DEVOICE[tail[pos]] + tail[pos + 1:]
    return tail, text[idx - 1] if idx else ""


def _pair(a, b, *, reward=False):
    if a is None or b is None:
        return 0.0
    w, x = a[0].text.replace("ё", "е"), b[0].text.replace("ё", "е")
    if w == x or w in WEAK or x in WEAK:
        return 0.0
    t, support = _tail(*a)
    u, other = _tail(*b)
    if reward:
        # A final ь after a sibilant does not change its sound (нож — найдёшь).
        t = re.sub(r"(?<=[жшчщ])ь$", "", t)
        u = re.sub(r"(?<=[жшчщ])ь$", "", u)
    rich = bool(support and support == other and support not in VOWELS)
    if t == u:
        if len(t) == 1:
            value = 0.85 if rich else 0.15
        else:
            value = 1.0 if rich else 0.9
        if w.endswith(("ть", "ться")) and x.endswith(("ть", "ться")):
            value *= 0.8
    elif len(t) == len(u) >= 3 and t[0] == u[0] and sum(i != j for i, j in zip(t, u)) == 1:
        value = 0.25
    else:
        return 0.0
    return value * (0.9 if len(a[0].stress) > 1 or len(b[0].stress) > 1 else 1.0)


def _rhymes(ends, *, reward=False):
    total = 0.0
    for start in range(0, len(ends), 4):
        block = ends[start:start + 4]
        if len(block) == 2:
            total += 2 * _pair(*block, reward=reward)
        else:
            block += [None] * (4 - len(block))
            total += 2 * max(sum(_pair(block[i], block[j], reward=reward) for i, j in pairs)
                             for pairs in SCHEMES)
    words = [end[0].text.replace("ё", "е") for end in ends if end]
    return total / len(ends) * len(set(words)) / max(len(words), 1)


def _score(lines: list[str], *, reward: bool) -> dict[str, float]:
    parsed = [_parse(line) for line in lines if line.strip()]
    if not parsed:
        parsed = [[]]
    if reward:
        for row in parsed:
            for i, word in enumerate(row):
                if word.text in REWARD_STRESS:
                    row[i] = word._replace(stress=REWARD_STRESS[word.text])
    best = -1.0
    for grid in GRIDS:
        scans = [_scan(words, *grid, reward=reward) for words in parsed]
        values = [s for s, _ in scans]
        fit = sum(values) / len(values)
        if reward:
            # A negative power mean emphasizes weak lines. The shift prevents
            # an uncertain reading near zero from nullifying the whole poem.
            inverse_squares = sum((s + 0.1) ** -2 for s in values)
            fit = max(0.0, min(fit, math.sqrt(len(values) / inverse_squares) - 0.1))
        if fit > best:
            best, best_values, ends = fit, values, [end for _, end in scans]
    words = [word for row in parsed for word in row]
    coverage = sum(bool(word.stress) for word in words) / max(1, len(words))
    result = {"meter": best, "rhyme": _rhymes(ends, reward=reward), "coverage": coverage}
    if reward:
        result.update(mean_meter=sum(best_values) / len(best_values), worst_line=min(best_values))
    return result


def score(lines: list[str]) -> dict[str, float]:
    """Original mean-based scores, retained for corpus and benchmark comparisons."""
    return _score(lines, reward=False)


def reward_scores(lines: list[str]) -> dict[str, float]:
    """Choose a shared grid by rhythm alone, then score rhymes on that grid."""
    return _score(lines, reward=True)
