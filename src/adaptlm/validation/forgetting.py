from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ForgettingMetrics:
    before: float
    after: float
    absolute: float
    relative: float

    @staticmethod
    def compute(before: float, after: float) -> "ForgettingMetrics":
        abs_f = before - after
        rel = abs_f / before if abs(before) > 1e-9 else 0.0
        return ForgettingMetrics(before=before, after=after, absolute=abs_f, relative=rel)
