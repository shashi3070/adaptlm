from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from adaptlm.data.schema import Example
from adaptlm.utils.common import load_jsonl, save_jsonl


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suf = p.suffix.lower()
    if suf == ".jsonl":
        return load_jsonl(p)
    if suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
            return data["data"]
        raise ValueError(f"Unsupported JSON structure in {p}")
    if suf == ".csv":
        with open(p, "r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported dataset format: {p}")


def load_examples(path: str | Path, domain: str = "general") -> list[Example]:
    rows = load_records(path)
    out: list[Example] = []
    for i, row in enumerate(rows):
        ex = Example.from_dict(row, default_domain=domain)
        if not ex.example_id:
            ex.example_id = f"{Path(path).stem}_{i:07d}"
        out.append(ex)
    return out


def save_examples(path: str | Path, examples: list[Example]) -> None:
    save_jsonl(path, [e.to_dict() for e in examples])


def load_hf_dataset(
    name: str,
    split: str = "train",
    input_field: str = "input",
    target_field: str = "target",
    domain: str = "general",
) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset(name, split=split)
    rows: list[Example] = []
    for i, row in enumerate(ds):
        mapped = dict(row)
        if input_field not in mapped or target_field not in mapped:
            if "text" in mapped and target_field == "target":
                mapped[input_field] = mapped["text"]
                mapped[target_field] = mapped.get("label", "")
            else:
                raise ValueError(f"HF dataset missing required fields {input_field}/{target_field}")
        ex = Example.from_dict(mapped, default_domain=domain)
        if not ex.example_id:
            ex.example_id = f"hf_{i:07d}"
        rows.append(ex)
    return rows
