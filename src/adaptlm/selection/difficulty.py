from __future__ import annotations

import numpy as np

from adaptlm.data.schema import Example


class DifficultyScorer:
    """Difficulty from model token-mean NLL; removable/clean data assumed."""

    def __init__(self, loss_cap: float = 20.0):
        self.loss_cap = loss_cap

    def score_from_losses(
        self, candidates: list[Example], losses: dict[str, float]
    ) -> dict[str, float]:
        vals = np.array(
            [min(max(float(losses.get(e.example_id, 0.0)), 0.0), self.loss_cap) for e in candidates]
        )
        if vals.size == 0:
            return {}
        lo, hi = float(vals.min()), float(vals.max())
        rng = max(hi - lo, 1e-8)
        norm = (vals - lo) / rng
        return {e.example_id: float(norm[i]) for i, e in enumerate(candidates)}
