from __future__ import annotations

import json
from pathlib import Path

from adaptlm.data.ingestion import load_examples

ROOT = Path(__file__).resolve().parents[1]


def test_compact_real_dataset_is_present_and_isolated() -> None:
    data_dir = ROOT / "datasets/pharma_real"
    names = {
        "synthetic_train": "train_synthetic.jsonl",
        "verified_train": "train_verified.jsonl",
        "validation": "validation.jsonl",
        "test_real": "test_real.jsonl",
        "general_replay": "general_replay.jsonl",
    }
    groups = {
        name: load_examples(data_dir / filename, domain="pharma")
        for name, filename in names.items()
    }
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    assert all(groups.values())
    assert manifest["counts"]["test_real"] == len(groups["test_real"])
    targets = {name: {e.target.lower() for e in items} for name, items in groups.items()}
    names_list = list(targets)
    for i, left in enumerate(names_list):
        for right in names_list[i + 1 :]:
            assert not targets[left] & targets[right], f"target overlap: {left}/{right}"
