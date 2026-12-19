from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from adaptlm.utils.common import RunPaths


def flatten_metrics(report: dict[str, Any]) -> dict[str, float]:
    rows: dict[str, float] = {}
    for section in ("domain", "general"):
        values = report.get(section, {})
        if isinstance(values, dict):
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    rows[f"{section}.{key}"] = float(value)
    real = report.get("real_world", {})
    if isinstance(real, dict):
        for name, values in real.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(value, (int, float)):
                        rows[f"real_world.{name}.{key}"] = float(value)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_charts(paths: RunPaths, metrics: dict[str, float], gpu_history: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    accuracy = {k: v for k, v in metrics.items() if k.endswith("exact_match")}
    if accuracy:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(accuracy)), list(accuracy.values()))
        ax.set_xticks(range(len(accuracy)))
        ax.set_xticklabels(list(accuracy.keys()), rotation=45, ha="right")
        ax.set_ylabel("Exact match")
        ax.set_title("AdaptLM exact-match metrics")
        fig.tight_layout()
        fig.savefig(paths.reports / "accuracy_comparison.png")
        plt.close(fig)
    if gpu_history:
        fig, ax = plt.subplots(figsize=(9, 4))
        for rank in sorted({int(r.get("rank", 0)) for r in gpu_history}):
            points = [r for r in gpu_history if int(r.get("rank", 0)) == rank]
            ax.plot([p["step"] for p in points], [p["allocated_gb"] for p in points], label=f"rank {rank}")
        ax.set_xlabel("Step")
        ax.set_ylabel("Allocated GPU memory (GB)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(paths.reports / "gpu_memory.png")
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate CSV and chart reports from AdaptLM outputs")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--experiment", default="")
    args = p.parse_args()
    paths = RunPaths.from_output_dir(args.output_dir)
    eval_path = paths.reports / "final_evaluation.json"
    metrics: dict[str, float] = {}
    if eval_path.exists():
        report = json.loads(eval_path.read_text(encoding="utf-8"))
        metrics = flatten_metrics(report)
        write_csv(paths.reports / "metrics.csv", [{"experiment": args.experiment or "run", **metrics}])
    gpu_path = paths.logs / "gpu_history.json"
    gpu_history = json.loads(gpu_path.read_text(encoding="utf-8")) if gpu_path.exists() else []
    write_csv(paths.reports / "gpu_history.csv", gpu_history)
    make_charts(paths, metrics, gpu_history)
    print(json.dumps({"metrics_csv": str(paths.reports / "metrics.csv"), "charts": str(paths.reports)}, indent=2))


if __name__ == "__main__":
    main()
