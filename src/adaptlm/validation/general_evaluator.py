from __future__ import annotations

from dataclasses import dataclass

from adaptlm.data.schema import Example
from adaptlm.validation.domain_evaluator import EvalResult, evaluate_predictions


@dataclass
class GeneralEvalResult:
    score: float
    details: dict[str, float]


class GeneralEvaluator:
    """General capability proxy evaluation on fixed held-out replay/eval sets."""

    def __init__(self, name: str = "general_proxy"):
        self.name = name

    def evaluate(self, predictions: dict[str, str], examples: list[Example]) -> GeneralEvalResult:
        r: EvalResult = evaluate_predictions(predictions, examples, semantic=False)
        return GeneralEvalResult(score=r.metrics["exact_match"], details=r.metrics)
