from __future__ import annotations

from adaptlm.data.cleaning import detect_conflicting_labels, validate_examples
from adaptlm.data.deduplication import exact_dedup, near_dedup
from adaptlm.data.schema import Example
from adaptlm.data.splitting import detect_leakage, split_examples


def ex(i: int, inp: str, target: str, cat: str = "drug", source: str = "verified") -> Example:
    return Example(
        input=inp,
        target=target,
        domain="pharma",
        category=cat,
        source=source,
        quality=1.0,
        example_id=f"e{i}",
    )


def test_schema_and_validation() -> None:
    rows = [ex(1, "abbr: ndc_cd full:", "national drug code"), ex(2, "", "bad")]
    valid, invalid = validate_examples(rows)
    assert len(valid) == 1 and len(invalid) == 1
    assert invalid[0]["reason"] == "missing_input_or_target"


def test_exact_and_near_dedup() -> None:
    rows = [
        ex(1, "abbr: ndc_cd full:", "national drug code"),
        ex(2, "abbr: ndc_cd full:", "national drug code"),
        ex(3, "abbr: gpi_cd full:", "generic product id"),
    ]
    assert len(exact_dedup(rows).kept) == 2
    near = near_dedup(rows, threshold=0.9)
    assert len(near.kept) <= 2


def test_conflicts_and_leakage() -> None:
    rows = [ex(1, "abbr: rx", "prescription"), ex(2, "abbr: rx", "refill")]
    assert len(detect_conflicting_labels(rows)) == 1
    splits = split_examples(rows, 0.5, 0.25, 0.25, seed=1)
    leaks = detect_leakage(splits["train"], splits["test"])
    assert isinstance(leaks, list)
