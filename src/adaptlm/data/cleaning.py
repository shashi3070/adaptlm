from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from adaptlm.data.schema import Example

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def validate_examples(examples: Iterable[Example]) -> tuple[list[Example], list[dict[str, str]]]:
    valid: list[Example] = []
    invalid: list[dict[str, str]] = []
    seen: set[str] = set()
    for ex in examples:
        if not ex.input.strip() or not ex.target.strip():
            invalid.append({"example_id": ex.example_id, "reason": "missing_input_or_target"})
            continue
        key = normalize_text(ex.input) + "||" + normalize_text(ex.target)
        if key in seen:
            invalid.append({"example_id": ex.example_id, "reason": "exact_duplicate"})
            continue
        seen.add(key)
        if not (0.0 <= ex.quality <= 1.0):
            invalid.append({"example_id": ex.example_id, "reason": "quality_out_of_range"})
            continue
        valid.append(ex)
    return valid, invalid


def detect_conflicting_labels(examples: Iterable[Example]) -> list[dict[str, object]]:
    by_input: dict[str, set[str]] = {}
    for ex in examples:
        by_input.setdefault(normalize_text(ex.input), set()).add(normalize_text(ex.target))
    conflicts = []
    for inp, targets in by_input.items():
        if len(targets) > 1:
            conflicts.append({"input_norm": inp, "targets": sorted(targets)})
    return conflicts


def dataset_stats(examples: list[Example]) -> dict[str, object]:
    cats = Counter(ex.category for ex in examples)
    srcs = Counter(ex.source for ex in examples)
    lengths = [len(ex.input) + len(ex.target) for ex in examples]
    return {
        "count": len(examples),
        "categories": dict(cats),
        "sources": dict(srcs),
        "avg_char_len": sum(lengths) / len(lengths) if lengths else 0.0,
        "min_char_len": min(lengths) if lengths else 0,
        "max_char_len": max(lengths) if lengths else 0,
    }
