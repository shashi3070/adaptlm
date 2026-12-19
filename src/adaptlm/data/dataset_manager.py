from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adaptlm.data.cleaning import dataset_stats, detect_conflicting_labels, validate_examples
from adaptlm.data.deduplication import exact_dedup, near_dedup
from adaptlm.data.ingestion import load_examples, save_examples
from adaptlm.data.schema import Example
from adaptlm.data.splitting import detect_leakage, split_examples


@dataclass
class PreparedData:
    train: list[Example]
    validation: list[Example]
    test: list[Example]
    stats: dict[str, Any]


class DatasetManager:
    def __init__(self, domain: str = "general"):
        self.domain = domain

    def prepare(
        self,
        source_path: str | Path,
        out_dir: str | Path,
        near_dedup_threshold: float | None = 0.95,
        seed: int = 42,
    ) -> PreparedData:
        examples = load_examples(source_path, domain=self.domain)
        valid, invalid = validate_examples(examples)
        conflicts = detect_conflicting_labels(valid)
        deduped = exact_dedup(valid).kept
        removed_near: list[Example] = []
        if near_dedup_threshold is not None:
            nd = near_dedup(deduped, threshold=near_dedup_threshold)
            deduped = nd.kept
            removed_near = nd.removed
        splits = split_examples(deduped, seed=seed)
        leaks = detect_leakage(splits["train"], splits["test"])
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_examples(out / "train.jsonl", splits["train"])
        save_examples(out / "validation.jsonl", splits["validation"])
        save_examples(out / "test.jsonl", splits["test"])
        stats = {
            "input_count": len(examples),
            "invalid": invalid,
            "conflicts": conflicts,
            "exact_dedup_count": len(valid) - len(exact_dedup(valid).kept),
            "near_dedup_removed": len(removed_near),
            "leakage": leaks,
            "train": dataset_stats(splits["train"]),
            "validation": dataset_stats(splits["validation"]),
            "test": dataset_stats(splits["test"]),
        }
        (out / "stats.json").write_text(__import__("json").dumps(stats, indent=2), encoding="utf-8")
        return PreparedData(splits["train"], splits["validation"], splits["test"], stats)
