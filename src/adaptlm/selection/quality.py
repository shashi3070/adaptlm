from __future__ import annotations

from adaptlm.data.cleaning import detect_conflicting_labels
from adaptlm.data.schema import Example


class QualityScorer:
    """Source-reliability, schema, domain, duplicate and conflict quality signals."""

    def __init__(
        self, source_reliability: dict[str, float] | None = None, default_quality: float = 0.5
    ):
        self.source_reliability = source_reliability or {
            "verified": 1.0,
            "dictionary": 0.95,
            "curated": 0.85,
            "synthetic": 0.6,
            "unknown": default_quality,
        }
        self.default_quality = default_quality

    def score(
        self, candidates: list[Example], known_conflicts: set[str] | None = None
    ) -> dict[str, float]:
        conflicts = set()
        for c in detect_conflicting_labels(candidates):
            conflicts.update(c["targets"])
        out: dict[str, float] = {}
        for ex in candidates:
            src = float(self.source_reliability.get(ex.source, self.default_quality))
            declared = float(max(0.0, min(1.0, ex.quality)))
            has_schema = 1.0 if ex.input.strip() and ex.target.strip() else 0.0
            conflict_penalty = (
                0.5 if (known_conflicts and ex.example_id in known_conflicts) else 1.0
            )
            out[ex.example_id] = (
                float(src * 0.4 + declared * 0.4 + has_schema * 0.2) * conflict_penalty
            )
        return out
