from __future__ import annotations

import math

import numpy as np

from adaptlm.data.schema import Example


class UncertaintyScorer:
    """Cheap token-mean entropy; optional MC dropout disagreement and candidate expansion disagreement.

    Cost: entropy = 1 forward pass/example; MC = k passes; candidate disagreement = k sampled continuations.
    """

    def __init__(self, n_samples: int = 3):
        self.n_samples = n_samples

    def score_from_logprobs(
        self, candidates: list[Example], token_logprobs: dict[str, list[float]]
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for ex in candidates:
            lp = token_logprobs.get(ex.example_id, [])
            if not lp:
                out[ex.example_id] = 0.0
                continue
            p = np.exp(np.clip(np.asarray(lp, dtype=np.float64), -50, 0))
            p = np.clip(p, 1e-12, 1.0)
            entropy = float(-(p * np.log(p)).sum())
            max_entropy = math.log(max(len(p), 2))
            out[ex.example_id] = entropy / max_entropy if max_entropy > 0 else 0.0
        return out

    def score_from_disagreement(
        self, candidates: list[Example], predictions: dict[str, list[str]]
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for ex in candidates:
            preds = predictions.get(ex.example_id, [])
            if not preds:
                out[ex.example_id] = 0.0
                continue
            counts: dict[str, int] = {}
            for p in preds:
                counts[p] = counts.get(p, 0) + 1
            n = len(preds)
            out[ex.example_id] = 1.0 - (max(counts.values()) / n)
        return out
