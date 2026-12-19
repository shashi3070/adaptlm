from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from adaptlm.data.schema import Example


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def exact_match(pred: str, ref: str) -> float:
    return float(normalize(pred) == normalize(ref))


def word_accuracy(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    if not r:
        return float(not p)

    from collections import Counter

    overlap = sum((Counter(p) & Counter(r)).values())
    return max(0.0, overlap / len(r))


def semantic_similarity(pred: str, ref: str) -> float:
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        v = model.encode([pred, ref], show_progress_bar=False)
        return float(cosine_similarity(v[:1], v[1:]).item())
    except Exception:
        return exact_match(pred, ref)


@dataclass
class EvalResult:
    metrics: dict[str, float]
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)


def evaluate_predictions(
    predictions: dict[str, str], examples: list[Example], semantic: bool = False
) -> EvalResult:
    metrics: dict[str, float] = {
        "count": 0,
        "exact_match": 0.0,
        "word_accuracy": 0.0,
        "semantic": 0.0,
    }
    per_cat: dict[str, dict[str, float]] = {}
    errors: list[dict[str, Any]] = []
    for ex in examples:
        pred = predictions.get(ex.example_id, "")
        em = exact_match(pred, ex.target)
        wa = word_accuracy(pred, ex.target)
        sem = semantic_similarity(pred, ex.target) if semantic else em
        metrics["count"] += 1
        metrics["exact_match"] += em
        metrics["word_accuracy"] += wa
        metrics["semantic"] += sem
        bucket = per_cat.setdefault(ex.category, {"count": 0, "exact_match": 0.0})
        bucket["count"] += 1
        bucket["exact_match"] += em
        if em < 1.0:
            errors.append(
                {
                    "example_id": ex.example_id,
                    "category": ex.category,
                    "prediction": pred,
                    "reference": ex.target,
                    "type": classify_error(pred, ex.target),
                }
            )
    n = max(metrics["count"], 1)
    for k in ("exact_match", "word_accuracy", "semantic"):
        metrics[k] /= n
    for b in per_cat.values():
        b["exact_match"] /= max(b["count"], 1)
    return EvalResult(metrics=metrics, per_category=per_cat, errors=errors)


def classify_error(pred: str, ref: str) -> str:
    p, r = normalize(pred), normalize(ref)
    if not p:
        return "unknown_abbreviation"
    if p in r:
        return "incomplete_expansion"
    if r in p:
        return "hallucinated_expansion"
    overlap = len(set(p.split()) & set(r.split())) / max(len(set(r.split())), 1)
    if overlap > 0.3:
        return "incorrect_expansion"
    if "code" in r and "identifier" in p or "identifier" in r and "code" in p:
        return "ambiguous_abbreviation"
    return "domain_confusion"
