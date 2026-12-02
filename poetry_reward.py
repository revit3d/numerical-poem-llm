"""Poetry reward shared by GRPO and the offline audit."""
import prosody
from verse_checks import text_scores


def _ramp(value, low, high):
    return min(1.0, max(0.0, (value - low) / (high - low)))


def aggregate(*, meter, worst_line, rhyme, relevance, coherence, novelty, format, language):
    """Bound the total by every required score and switch off rhyme on weak text."""
    required = (meter, relevance, coherence, novelty, format, language)
    if not all(0 <= x <= 1 for x in (*required, rhyme, worst_line)):
        raise ValueError("Reward components must be finite numbers in [0, 1]")
    gate = min(
        _ramp(min(required), 0.60, 0.85),
        _ramp(worst_line, 0.45, 0.65),
        _ramp(novelty, 0.75, 1.0),  # one duplicated line out of eight switches off rhyme
    )
    # Topic keywords alone must not lift an incoherent text. Once relevance
    # reaches coherence, only better coherence can lift the semantic score.
    meaning = coherence * min(relevance, coherence)
    base = meter * meaning * novelty * format * language
    bonus = 0.25 * base * gate * rhyme
    return {"meaning": meaning, "rhyme_gate": gate, "rhyme_bonus": bonus,
            "reward": 0.75 * base + bonus}


def score_poem(poem: str, relevance: float, coherence: float) -> dict[str, float]:
    """Score a single completion, retaining all components for diagnostics."""
    scan = prosody.reward_scores(poem.splitlines())
    checks = text_scores(poem)
    scores = aggregate(
        meter=scan["meter"], worst_line=scan["worst_line"], rhyme=scan["rhyme"],
        relevance=relevance, coherence=coherence, novelty=checks["novelty"],
        format=checks["format"], language=checks["language"],
    )
    return dict(**scan, **checks, relevance=relevance, coherence=coherence, **scores)


def make_reward(judge):
    """Pass the returned function to GRPOTrainer with poetry_data.grpo_examples."""
    def poetry_reward(completions, topic, **kwargs):
        if len(completions) != len(topic):
            raise ValueError("Expected one topic per completion")
        marks = judge(topic, completions)
        return [
            score_poem(poem, mark["relevance"], mark["coherence"])["reward"]
            for poem, mark in zip(completions, marks, strict=True)
        ]

    return poetry_reward
