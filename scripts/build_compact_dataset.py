from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from adaptlm.data.ingestion import save_examples
from adaptlm.data.schema import Example

HEALTH_DOMAINS = {"healthcare_pharma", "healthcare_claims"}
REAL_SOURCES = {"verified", "synthea_csv_dictionary", "cms_synpuf_dug"}


def category_for(target: str) -> str:
    text = target.lower()
    rules = [
        ("prescriber", ("physician", "prescriber", "provider", "nurse", "specialty")),
        ("drug", ("drug", "medication", "ndc", "gpi", "product", "ingredient", "manufacturer")),
        ("prescription", ("prescription", "refill", "dispens", "dosage", "rx")),
        ("patient", ("patient", "birth", "gender", "age", "record number", "identifier")),
        ("payer", ("claim", "payer", "insurance", "policy", "reimbursement", "premium")),
        ("lab", ("laboratory", "specimen", "test code", "result value", "vital", "measurement")),
        ("encounter", ("admission", "discharge", "encounter", "visit", "facility", "unit code")),
        ("diagnosis", ("diagnosis", "procedure", "treatment", "clinical", "adverse", "allergy")),
    ]
    for name, needles in rules:
        if any(needle in text for needle in needles):
            return name
    return "healthcare"


def stable_id(prefix: str, row: dict[str, Any]) -> str:
    key = "|".join(str(row.get(name, "")) for name in ("domain", "source", "split", "column", "table", "target"))
    return f"{prefix}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"


def to_example(row: dict[str, Any], out_name: str) -> Example:
    column = str(row.get("column", "")).strip()
    target = str(row.get("target", "")).strip()
    original_domain = str(row.get("domain", "")).strip()
    original_source = str(row.get("source", "verified")).strip()
    domain = "pharma" if original_domain in HEALTH_DOMAINS else "general"
    synthetic = original_source == "generated"
    source = "synthetic" if synthetic else original_source
    return Example(
        input=f"abbr: {column}\nhints: domain={domain}\nfull:",
        target=target,
        domain=domain,
        category=category_for(target) if domain == "pharma" else original_domain,
        source=source,
        quality=0.8 if synthetic else 1.0,
        example_id=stable_id(out_name, row),
        metadata={
            "table": str(row.get("table", "")),
            "context": str(row.get("context", "")),
            "source_split": str(row.get("split", "")),
            "source_domain": original_domain,
            "source_source": original_source,
        },
    )


def select_rows(rows: list[dict[str, Any]], limit: int, key: str, used_targets: set[str]) -> list[Example]:
    chosen: list[Example] = []
    seen_inputs: set[str] = set()
    for row in rows:
        if len(chosen) >= limit:
            break
        target = str(row.get("target", "")).strip().lower()
        column = str(row.get("column", "")).strip().lower()
        if not target or not column or target in used_targets:
            continue
        if (column, target) in seen_inputs:
            continue
        example = to_example(row, key)
        if example.input in seen_inputs:
            continue
        used_targets.add(target)
        seen_inputs.add(example.input)
        chosen.append(example)
    return chosen


def check_isolation(groups: dict[str, list[Example]]) -> None:
    targets: dict[str, set[str]] = {name: {e.target.lower() for e in items} for name, items in groups.items()}
    names = list(targets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = targets[left] & targets[right]
            if overlap:
                raise ValueError(f"target overlap between {left} and {right}: {sorted(overlap)[:3]}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build a compact AdaptLM dataset from processed ColexPand data")
    p.add_argument("--source", required=True, help="Path to processed context.jsonl")
    p.add_argument("--out-dir", default="datasets/pharma_real")
    p.add_argument("--synthetic-train", type=int, default=600)
    p.add_argument("--verified-train", type=int, default=300)
    p.add_argument("--validation", type=int, default=20)
    p.add_argument("--test", type=int, default=16)
    p.add_argument("--general-replay", type=int, default=200)
    args = p.parse_args()

    buckets: dict[str, list[dict[str, Any]]] = {
        "synthetic_train": [],
        "verified_train": [],
        "validation": [],
        "test_real": [],
        "general_replay": [],
    }
    with open(args.source, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                domain = str(row.get("domain", ""))
                source = str(row.get("source", ""))
                split = str(row.get("split", ""))
                if domain in HEALTH_DOMAINS:
                    if split == "train" and source == "generated":
                        buckets["synthetic_train"].append(row)
                    elif split == "train" and source in REAL_SOURCES:
                        buckets["verified_train"].append(row)
                    elif split == "valid" and source in REAL_SOURCES:
                        buckets["validation"].append(row)
                    elif split == "test" and source in REAL_SOURCES:
                        buckets["test_real"].append(row)
                elif split == "train" and source and source != "generated" and domain:
                    buckets["general_replay"].append(row)

    limits = {
        "synthetic_train": args.synthetic_train,
        "verified_train": args.verified_train,
        "validation": args.validation,
        "test_real": args.test,
        "general_replay": args.general_replay,
    }
    used_targets: set[str] = set()
    groups: dict[str, list[Example]] = {}
    for name in ("test_real", "validation", "verified_train", "synthetic_train", "general_replay"):
        groups[name] = select_rows(buckets[name], limits[name], name, used_targets)
    check_isolation(groups)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filenames = {
        "synthetic_train": "train_synthetic.jsonl",
        "verified_train": "train_verified.jsonl",
        "validation": "validation.jsonl",
        "test_real": "test_real.jsonl",
        "general_replay": "general_replay.jsonl",
    }
    for name, examples in groups.items():
        save_examples(out_dir / filenames[name], examples)
    counts = {name: len(items) for name, items in groups.items()}
    manifest = {
        "source": str(Path(args.source).resolve()),
        "counts": counts,
        "selection": {
            "health_domains": sorted(HEALTH_DOMAINS),
            "real_sources": sorted(REAL_SOURCES),
            "target_isolation": "all targets unique across generated groups",
        },
        "files": {name: filenames[name] for name in groups},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
