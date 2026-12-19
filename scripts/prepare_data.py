from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptlm.data.dataset_manager import DatasetManager
from adaptlm.utils.common import load_yaml, save_json, set_seed


def main() -> None:
    p = argparse.ArgumentParser(
        description="Prepare AdaptLM datasets with cleaning, dedup, splitting and leakage checks"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--source", required=True, help="JSONL/JSON/CSV source file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--domain", default="pharma")
    p.add_argument("--near-dedup-threshold", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)
    load_yaml(args.config)
    result = DatasetManager(domain=args.domain).prepare(
        source_path=args.source,
        out_dir=args.out_dir,
        near_dedup_threshold=args.near_dedup_threshold,
        seed=args.seed,
    )
    save_json(Path(args.out_dir) / "prepare_summary.json", result.stats)
    print(
        json.dumps(
            {
                "out_dir": args.out_dir,
                "train": len(result.train),
                "validation": len(result.validation),
                "test": len(result.test),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
