"""Russian meter and rhyme. See README.md for dictionary sources and limitations."""
from __future__ import annotations

import gzip
import math
import re
import unicodedata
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
# Keep the original grids first to preserve tie-breaking.
REWARD_GRIDS = (GRIDS + [(2, phase, feet) for feet in (3, 6) for phase in (1, 0)]
                + [(3, phase, 5) for phase in range(3)])
# GRPO-only repairs and alternatives to the lexicon, in zero-based syllables.
REWARD_STRESS = {
    "старик": (1,), "глядя": (0,), "подсобить": (2,),
    "молча": (0,), "пошире": (1,), "напополам": (3,), "ползерна": (2,),
    "кора": (1,), "корою": (1,), "кита": (1,), "нужны": (1,), "ушко": (0,),
    "замер": (0, 1), "потом": (0, 1), "вали": (0, 1), "полны": (0, 1),
    "лету": (0, 1), "кладу": (0, 1), "шага": (0, 1), "мочи": (0, 1),
    "суку": (0, 1), "пола": (0, 1), "утра": (0, 1), "ворот": (0, 1),
    "узнаю": (1, 2), "погасите": (1, 2), "помочь": (0, 1), "знаком": (0, 1),
}


@lru_cache(maxsize=2)
def _forms(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        next(stream)
        return {w: tuple(map(int, positions)) for w, *positions in (s.split("\t") for s in stream)}


@lru_cache(maxsize=1)
def _tables():
    def read_gz(name):
        with gzip.open(ROOT / name, "rt", encoding="utf-8") as stream:
            return {w: int(i.split(",")[0]) for w, i in (row.split("\t") for row in stream)}

    extra = EXTRA.copy()
    for name in ("ru-class-a.tsv", "ru-locative.tsv"):
        for word, indices in _forms(name).items():
            extra[word] = extra.get(word, ()) + indices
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


GENITIVE = set("без для до из от у около возле вокруг мимо после против среди".split())
PRICE_CUES = set("рубль рубля рублей копейку копейки копеек доллар доллара долларов "
                 "евро денег дорого дёшево дешево недорого".split())

# Each reading maps its zero-based syllable to disambiguating words on the left.
LEFT_CUES = {
    "лету": {0: {"к"}, 1: {"на"}},
    "утра": {1: GENITIVE | {"с", "со"}},
    "суку": {1: {"на"}},
    "шага": {0: GENITIVE | {"ни", "одного"}, 1: {"два", "три", "четыре"}},
    "мочи": {0: {"нет"}, 1: {"анализ", "запах", "не"}},
    "ворот": {0: {"за", "под", "поправил", "поправила", "поправляла"}, 1: GENITIVE},
    "пола": {0: GENITIVE | {"с"}},
    "потом": {0: {"облился", "облилась", "обливаясь", "холодным"}, 1: {"а", "на"}},
    "знаком": {0: {"под"}, 1: {"уже", "давно", "хорошо"}},
    "замок": {0: {"рыцарский", "средневековый"}, 1: {"навесной", "дверной"}},
    "мука": {0: {"душевная", "невыносимая"}, 1: {"пшеничная", "ржаная"}},
    "помочь": {0: {"на", "в"}},
}


def _context(word: Word, tokens: list[str], i: int) -> int | None:
    """A local cue may disambiguate a word before any metrical grid is tried."""
    w = word.text
    prev = tokens[i - 1] if i else ""
    following = tokens[i + 1] if i + 1 < len(tokens) else ""
    for stress, cues in LEFT_CUES.get(w, {}).items():
        if prev in cues:
            return stress
    if w == "стоит":
        nearby = tokens[max(0, i - 4):i + 5]
        if PRICE_CUES.intersection(nearby):
            return 0
        if following in {"у", "возле", "перед", "за", "над", "рядом", "неподвижно"} or (
            not following and {"у", "возле", "перед", "рядом", "неподвижно"}.intersection(nearby)
        ):
            return 1
        if "сколько" in nearby and not {"минут", "часов", "дней", "лет", "времени"}.intersection(nearby):
            return 0
    elif w == "плачу":
        if following in {"деньги", "налог", "долг", "картой", "наличными"}:
            return 1
        if following in {"навзрыд", "горько"} or prev in {"горько", "безутешно"}:
            return 0
    elif w == "мочи" and tokens[max(0, i - 2):i] == ["что", "есть"]:
        return 0
    elif w == "пола":
        if following in {"пиджака", "пальто", "плаща", "шинели"} or prev.endswith("нула"):
            return 1
    elif w == "кладу":
        if prev in {"к", "ко", "по"} or prev.endswith(("ому", "ему")):
            return 0
        if "я" in tokens or following in {"в", "на", "под"}:
            return 1
    elif w == "погасите":
        if prev == "вы" or "если" in tokens:
            return 1
        if i == 0 or prev == "пожалуйста":
            return 2
    elif w == "узнаю":
        if {"завтра", "скоро"}.intersection(tokens):
            return 1
        if "всегда" in tokens:
            return 2
    elif w == "помочь":
        if {"нечем", "хочу", "могу", "можешь", "можно", "нужно", "надо", "готов"}.intersection(tokens):
            return 1

    # The TSV entries are 1-based character offsets. Class A lists genitive
    # singular first, nominative plural second. The other table lists locatives.
    # Don't interpret nominal -ние as a plural adjective (движение руки́).
    plural = prev.endswith(("ые", "ьи", "кие", "гие", "хие", "шие", "чие", "щие", "жие")) or (
        prev in {"мои", "твои", "наши", "ваши", "эти"}
    )
    if prev in GENITIVE or plural:
        forms = _forms("ru-class-a.tsv").get(w)
    elif prev in {"в", "во", "на"}:
        forms = _forms("ru-locative.tsv").get(w)
    else:
        return None
    if forms:
        pos = forms[1 if plural else 0] - 1
        if pos in word.vowels:
            return word.vowels.index(pos)
    return None


def _parse_reward(line: str) -> list[Word]:
    result = []
    # Keep consonant-only prepositions in the context, but out of the scansion.
    for clause in re.split(r"[,.!?…:;]", unicodedata.normalize("NFC", line.lower())):
        raw = re.findall(r"[а-яё\u0301]+", clause)
        tokens = [t.replace("\u0301", "") for t in raw]
        for i, t in enumerate(tokens):
            word = _word(t)
            if not word.vowels:
                continue
            stress = REWARD_STRESS.get(t, word.stress)
            if len(stress) > 1:
                cue = _context(word, tokens, i)
                if cue is not None and cue in stress:
                    stress = (cue,)
                # User-supplied accents can only narrow admissible readings.
                if raw[i].count("\u0301") == 1:
                    pos = raw[i].index("\u0301") - 1
                    if pos in word.vowels and (marked := word.vowels.index(pos)) in stress:
                        stress = (marked,)
                if len(stress) > 1 and (t == "помочь" or (t == "потом" and len(tokens) == 1)):
                    # Prefer the common verb and standalone temporal adverb.
                    stress = (1,)
            result.append(word if stress == word.stress else word._replace(stress=stress))
    return result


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

            if len(word.stress) == 1:
                stress = word.stress[0]
                cost += penalty(stress)
            else:
                penalties = [penalty(s) for s in word.stress]
                best = min(penalties)
                stress = word.stress[penalties.index(best)]
                # Split the weight between the best fit and the mean across
                # permissible readings. Keep the old flat penalty in score().
                cost += (best + sum(penalties) / len(penalties)) / 2 if reward else best + 0.04
            if word.text not in WEAK and (offset + stress - phase) % step == 0:
                hits += 1
            elif reward and n == 1 and word.text not in WEAK and word.text not in {"как", "что"}:
                offbeat_monos += 1
            if last:
                end = (word, stress)
        offset += n
    cost += 0.17 * max(0, feet - 1 - hits)  # allow a pyrrhic
    if reward:
        # Allow one extra accent in normal speech. Even a three-foot trochee
        # should penalize a bare list of five stressed monosyllables.
        bare_list = hits + offbeat_monos == offset == len(words)
        cost += 0.32 * max(0, offbeat_monos - (0 if bare_list else 1))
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
    if reward:
        return value / (len(a[0].stress) * len(b[0].stress))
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
    parse = _parse_reward if reward else _parse
    parsed = [parse(line) for line in lines if line.strip()]
    if not parsed:
        parsed = [[]]
    best = -1.0
    for grid in REWARD_GRIDS if reward else GRIDS:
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
