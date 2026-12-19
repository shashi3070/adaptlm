from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adaptlm.data.schema import Example
from adaptlm.selection.difficulty import DifficultyScorer
from adaptlm.selection.diversity import DiversityScorer
from adaptlm.selection.novelty import NoveltyScorer
from adaptlm.selection.quality import QualityScorer
from adaptlm.selection.uncertainty import UncertaintyScorer


@dataclass
class ScoreBundle:
    novelty: dict[str, float] = field(default_factory=dict)
    difficulty: dict[str, float] = field(default_factory=dict)
    diversity: dict[str, float] = field(default_factory=dict)
    quality: dict[str, float] = field(default_factory=dict)
    uncertainty: dict[str, float] = field(default_factory=dict)
    combined: dict[str, float] = field(default_factory=dict)


class InformationScorer:
    def __init__(self, config, quality_scorer: QualityScorer | None = None):
        self.config = config
        self.weights = config.weights.normalized()
        self.novelty = NoveltyScorer(config.embedding_model, config.max_candidates_for_embeddings)
        self.difficulty = DifficultyScorer(config.difficulty_loss_cap)
        self.diversity = DiversityScorer(config.diversity_clusters)
        self.quality = quality_scorer or QualityScorer()
        self.uncertainty = UncertaintyScorer()

    @staticmethod
    def _clip01(values: dict[str, float]) -> dict[str, float]:
        return {k: float(np.clip(v, 0.0, 1.0)) for k, v in values.items()}

    def score(
        self,
        candidates: list[Example],
        selected: list[Example],
        losses: dict[str, float] | None = None,
        token_logprobs: dict[str, list[float]] | None = None,
        predictions: dict[str, list[str]] | None = None,
    ) -> ScoreBundle:
        novelty = self._clip01(self.novelty.score(candidates, selected))
        difficulty = self._clip01(self.difficulty.score_from_losses(candidates, losses or {}))
        diversity = self._clip01(self.diversity.score(candidates, selected))
        quality = self._clip01(self.quality.score(candidates))
        if token_logprobs:
            uncertainty = self._clip01(
                self.uncertainty.score_from_logprobs(candidates, token_logprobs)
            )
        elif predictions:
            uncertainty = self._clip01(
                self.uncertainty.score_from_disagreement(candidates, predictions)
            )
        else:
            uncertainty = {e.example_id: 0.0 for e in candidates}
        combined: dict[str, float] = {}
        for e in candidates:
            i = e.example_id
            combined[i] = (
                self.weights.novelty * novelty.get(i, 0.0)
                + self.weights.difficulty * difficulty.get(i, 0.0)
                + self.weights.diversity * diversity.get(i, 0.0)
                + self.weights.quality * quality.get(i, 0.0)
                + self.weights.uncertainty * uncertainty.get(i, 0.0)
            )
        return ScoreBundle(novelty, difficulty, diversity, quality, uncertainty, combined)

    def select(self, candidates: list[Example], n: int, bundle: ScoreBundle) -> list[Example]:
        strategy = self.config.strategy
        key = {
            "random": None,
            "quality_only": bundle.quality,
            "difficulty_only": bundle.difficulty,
            "novelty_only": bundle.novelty,
            "diversity_only": bundle.diversity,
            "information_guided": bundle.combined,
        }.get(strategy, bundle.combined)
        if key is None:
            rng = np.random.default_rng(self.config.diversity_clusters)
            idx = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
            return [candidates[i] for i in idx]
        ranked = sorted(candidates, key=lambda e: key.get(e.example_id, 0.0), reverse=True)
        return ranked[: min(n, len(ranked))]
