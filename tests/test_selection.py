from __future__ import annotations

from adaptlm.data.schema import Example
from adaptlm.selection.difficulty import DifficultyScorer
from adaptlm.selection.information_scorer import InformationScorer
from adaptlm.selection.novelty import NoveltyScorer
from adaptlm.utils.config import SelectionConfig, SelectionWeights


def ex(i: int, text: str, cat: str = "drug") -> Example:
    return Example(
        input=text,
        target="meaning",
        example_id=f"s{i}",
        category=cat,
        source="verified",
        quality=1.0,
    )


def test_weights_normalized() -> None:
    w = SelectionWeights(1, 1, 1, 1, 1).normalized()
    assert abs(sum([w.novelty, w.difficulty, w.diversity, w.quality, w.uncertainty]) - 1) < 1e-8


def test_novelty_and_difficulty() -> None:
    a, b = ex(1, "alpha beta"), ex(2, "alpha beta")
    ns = NoveltyScorer().score([a, b], [a])
    assert ns["s1"] == 0.0
    ds = DifficultyScorer().score_from_losses([a, b], {"s1": 0.1, "s2": 2.0})
    assert ds["s2"] == 1.0 and ds["s1"] == 0.0


def test_combined_selection_strategy() -> None:
    cfg = SelectionConfig(strategy="difficulty_only", weights=SelectionWeights(0, 1, 0, 0, 0))
    scorer = InformationScorer(cfg)
    cands = [ex(1, "a"), ex(2, "b")]
    bundle = scorer.score(cands, [], losses={"s1": 0.0, "s2": 1.0})
    chosen = scorer.select(cands, 1, bundle)
    assert chosen[0].example_id == "s2"
