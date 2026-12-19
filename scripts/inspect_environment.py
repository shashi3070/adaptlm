from __future__ import annotations

import argparse
import json

from adaptlm.training.distributed import print_hardware_report


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect hardware for AdaptLM")
    p.add_argument("--json", action="store_true", help="print raw JSON report")
    args = p.parse_args()
    report = print_hardware_report()
    if args.json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
