from __future__ import annotations

from dataclasses import dataclass

from adaptlm.data.schema import Example
from adaptlm.validation.domain_evaluator import EvalResult, evaluate_predictions


@dataclass
class RealWorldReport:
    overall: EvalResult
    unseen_abbreviation: EvalResult | None = None
    unseen_combination: EvalResult | None = None
    ood: EvalResult | None = None
    real_schema: EvalResult | None = None


def split_by_metadata(examples: list[Example]) -> dict[str, list[Example]]:
    buckets: dict[str, list[Example]] = {
        "overall": examples,
        "unseen_abbreviation": [],
        "unseen_combination": [],
        "ood": [],
        "real_schema": [],
    }
    for ex in examples:
        tag = str((ex.metadata or {}).get("eval_bucket", ""))
        if tag in buckets:
            buckets[tag].append(ex)
    return buckets


def evaluate_real_world(
    predictions: dict[str, str], examples: list[Example], semantic: bool = True
) -> RealWorldReport:
    b = split_by_metadata(examples)

    def ev(xs: list[Example]) -> EvalResult | None:
        return evaluate_predictions(predictions, xs, semantic=semantic) if xs else None

    return RealWorldReport(
        overall=ev(b["overall"]) or evaluate_predictions({}, [], semantic=semantic),
        unseen_abbreviation=ev(b["unseen_abbreviation"]),
        unseen_combination=ev(b["unseen_combination"]),
        ood=ev(b["ood"]),
        real_schema=ev(b["real_schema"]),
    )
