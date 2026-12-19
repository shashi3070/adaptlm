from __future__ import annotations

import pytest

from adaptlm.data.schema import Example
from adaptlm.validation.domain_evaluator import classify_error, evaluate_predictions, word_accuracy
from adaptlm.validation.error_analyzer import ErrorAnalyzer
from adaptlm.validation.forgetting import ForgettingMetrics


def test_metrics_and_error_analysis() -> None:
    exs = [
        Example(input="a", target="national drug code", example_id="1", category="drug"),
        Example(input="b", target="prescriber identifier", example_id="2", category="prescriber"),
    ]
    preds = {"1": "national drug code", "2": "prescriber code"}
    r = evaluate_predictions(preds, exs)
    assert r.metrics["exact_match"] == 0.5
    assert r.metrics["count"] == 2
    assert ErrorAnalyzer().analyze(r)["error_types"]
    assert 0 <= word_accuracy("prescriber code", "prescriber identifier") <= 1
    assert classify_error("", "x") == "unknown_abbreviation"


def test_forgetting() -> None:
    f = ForgettingMetrics.compute(0.8, 0.7)
    assert f.absolute == pytest.approx(0.1)
    assert f.relative > 0
