from __future__ import annotations

from collections import Counter

from adaptlm.validation.domain_evaluator import EvalResult


class ErrorAnalyzer:
    def analyze(self, result: EvalResult) -> dict[str, object]:
        types = Counter(e["type"] for e in result.errors)
        cats = {c: v["exact_match"] for c, v in result.per_category.items()}
        worst = sorted(cats.items(), key=lambda kv: kv[1])[:5]
        return {
            "error_types": dict(types),
            "category_accuracy": cats,
            "weakest_categories": worst,
            "recommended_focus": [c for c, _ in worst[:3]],
        }
