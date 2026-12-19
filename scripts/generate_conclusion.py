from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptlm.utils.common import RunPaths


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def nested(data: Any, *keys: str) -> Any:
    current = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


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


def gpu_summary(history: list[dict[str, Any]]) -> dict[str, float | None]:
    values = []
    utilization = []
    for row in history:
        try:
            values.append(float(row.get("allocated_gb", 0.0)))
        except (TypeError, ValueError):
            pass
        try:
            utilization.append(float(row.get("gpu_utilization", 0.0)))
        except (TypeError, ValueError):
            pass
    return {
        "samples": len(history),
        "max_allocated_gb": round(max(values), 3) if values else None,
        "last_allocated_gb": round(values[-1], 3) if values else None,
        "max_utilization_percent": round(max(utilization), 1) if utilization else None,
    }


def adaptive_summary(report: dict[str, Any]) -> dict[str, Any]:
    iterations = report.get("iterations", [])
    if not isinstance(iterations, list):
        iterations = []
    decisions = [str(item.get("decision", "")) for item in iterations if isinstance(item, dict)]
    replay = []
    for item in iterations:
        if isinstance(item, dict) and isinstance(item.get("replay_ratio"), (int, float)):
            replay.append(round(float(item["replay_ratio"]), 4))
    return {
        "selected_total": report.get("selected_total"),
        "iterations": len(iterations),
        "initial_domain_exact_match": nested(report, "initial_domain", "exact_match"),
        "final_domain_exact_match": report.get("final_domain"),
        "initial_general_exact_match": nested(report, "initial_general", "exact_match"),
        "final_general_exact_match": report.get("final_general"),
        "total_seconds": report.get("total_seconds"),
        "decisions": decisions,
        "replay_ratios": replay,
    }


def delta(baseline: dict[str, float], final: dict[str, float], key: str) -> float | None:
    if key not in baseline or key not in final:
        return None
    return round(final[key] - baseline[key], 6)


def collect_summary(
    output_dir: str | Path,
    experiment: str,
    mode: str,
    model_name: str,
    baseline_file: str | Path = "",
) -> dict[str, Any]:
    paths = RunPaths.from_output_dir(output_dir)
    reports = paths.reports
    baseline_path = Path(baseline_file) if baseline_file else reports / "baseline_evaluation.json"
    adaptive_candidates = [
        reports / "adaptive_report.json",
        paths.root / "adaptive" / "reports" / "adaptive_report.json",
    ]
    adaptive_path = next((path for path in adaptive_candidates if path.exists()), adaptive_candidates[0])
    baseline = read_json(baseline_path, {})
    final = read_json(reports / "final_evaluation.json", {})
    adaptive = read_json(adaptive_path, {})
    hardware = read_json(reports / "hardware.json", {})
    status = read_json(reports / "run_status.json", {})
    manifest = read_json(reports / "data_manifest.json", {})
    metadata = read_json(reports / "run_metadata.json", {})
    history = read_json(paths.logs / "gpu_history.json", [])
    if not isinstance(history, list):
        history = []
    baseline_metrics = flatten_metrics(baseline) if isinstance(baseline, dict) else {}
    final_metrics = flatten_metrics(final) if isinstance(final, dict) else {}
    delta_keys = [
        "domain.exact_match",
        "domain.word_accuracy",
        "domain.semantic",
        "general.exact_match",
        "general.semantic",
    ]
    deltas = {key: delta(baseline_metrics, final_metrics, key) for key in delta_keys}
    artifacts = {}
    for name, path in {
        "baseline_evaluation.json": baseline_path,
        "final_evaluation.json": reports / "final_evaluation.json",
        "adaptive_report.json": adaptive_path,
        "hardware.json": reports / "hardware.json",
        "run_status.json": reports / "run_status.json",
        "data_manifest.json": reports / "data_manifest.json",
        "run_metadata.json": reports / "run_metadata.json",
        "metrics.csv": reports / "metrics.csv",
        "accuracy_comparison.png": reports / "accuracy_comparison.png",
        "gpu_memory.png": reports / "gpu_memory.png",
    }.items():
        if path.exists():
            artifacts[name] = str(path)
    return {
        "experiment": experiment,
        "mode": mode,
        "model_name": model_name or nested(metadata, "model_name") or "unavailable",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware,
        "data_manifest": manifest,
        "run_metadata": metadata,
        "status": status,
        "baseline_metrics": baseline_metrics,
        "final_metrics": final_metrics,
        "deltas": deltas,
        "adaptive": adaptive_summary(adaptive) if isinstance(adaptive, dict) else {},
        "gpu": gpu_summary(history),
        "artifacts": artifacts,
    }


def format_value(value: Any, precision: int = 6) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.{precision}f}"
    if value is None or value == "":
        return "unavailable"
    return str(value)


def build_conclusion(summary: dict[str, Any]) -> str:
    hardware = summary["hardware"] if isinstance(summary["hardware"], dict) else {}
    manifest = summary["data_manifest"] if isinstance(summary["data_manifest"], dict) else {}
    status = summary["status"] if isinstance(summary["status"], dict) else {}
    adaptive = summary["adaptive"] if isinstance(summary["adaptive"], dict) else {}
    baseline = summary["baseline_metrics"]
    final = summary["final_metrics"]
    deltas = summary["deltas"]
    gpus = hardware.get("gpus", [])
    gpu_names = ", ".join(str(item.get("name", "unknown")) for item in gpus) if isinstance(gpus, list) else "unavailable"
    counts = manifest.get("counts", {}) if isinstance(manifest, dict) else {}
    artifact_lines = [f"- `{name}`" for name in sorted(summary["artifacts"])] or ["- No report artifacts were found."]
    limitations = [
        "This is an execution report, not a confirmed research result.",
        "The compact dataset is a deterministic subset of processed ColexPand data, not the full corpus.",
        "Final test data was reserved for the final evaluation step.",
    ]
    if summary["mode"].lower().startswith("smoke"):
        limitations.append("Smoke settings were used; the metrics do not represent Qwen3-1.7B-Base performance.")
    if adaptive.get("selected_total") in (None, 0):
        limitations.append("The adaptive controller did not report any selected examples.")
    lines = [
        "# AdaptLM run conclusion",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Experiment: `{summary['experiment']}`",
        f"- Mode: `{summary['mode']}`",
        f"- Model: `{summary['model_name']}`",
        "",
        "## Environment",
        "",
        f"- CUDA available: `{format_value(hardware.get('cuda_available'))}`",
        f"- PyTorch CUDA: `{format_value(hardware.get('torch_cuda_version'))}`",
        f"- Visible GPUs: `{format_value(hardware.get('gpu_count', 0), 0)}`",
        f"- GPU names: `{gpu_names}`",
        f"- CPU cores: `{format_value(hardware.get('cpu_count', 0), 0)}`",
        "",
        "## Data",
        "",
    ]
    if counts:
        lines.extend(f"- `{name}`: `{format_value(value, 0)}` examples" for name, value in sorted(counts.items()))
    else:
        lines.append("- Data manifest was not available.")
    lines.extend(
        [
            "",
            "## Process status",
            "",
            f"- Training return code: `{format_value(nested(status, 'train', 'returncode'), 0)}`",
            f"- Adaptive return code: `{format_value(nested(status, 'adaptive', 'returncode'), 0)}`",
            f"- Final evaluation return code: `{format_value(nested(status, 'final_evaluation', 'returncode'), 0)}`",
            f"- Selected examples: `{format_value(adaptive.get('selected_total'), 0)}`",
            f"- Adaptive iterations: `{format_value(adaptive.get('iterations'), 0)}`",
            f"- Replay ratios: `{json.dumps(adaptive.get('replay_ratios', []))}`",
            "",
            "## Metrics from generated reports",
            "",
            "| Metric | Baseline | Final | Delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in ["domain.exact_match", "domain.word_accuracy", "domain.semantic", "general.exact_match", "general.semantic"]:
        lines.append(
            f"| `{key}` | {format_value(baseline.get(key))} | {format_value(final.get(key))} | {format_value(deltas.get(key))} |"
        )
    real_world = final.get("real_world.overall.semantic") if "real_world.overall.semantic" in final else final.get("real_world.overall.exact_match")
    lines.extend(
        [
            "",
            f"- Final real-world metric available: `{format_value(real_world)}`",
            f"- GPU samples: `{format_value(summary['gpu'].get('samples'), 0)}`",
            f"- Peak allocated memory: `{format_value(summary['gpu'].get('max_allocated_gb'), 3)}` GB",
            "",
            "## Artifacts",
            "",
            *artifact_lines,
            "",
            "## Limitations",
            "",
            *[f"- {item}" for item in limitations],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a factual conclusion from AdaptLM run artifacts")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--summary-dir", default="")
    parser.add_argument("--experiment", default="adaptlm_run")
    parser.add_argument("--mode", default="unspecified")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--baseline-file", default="")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    paths = RunPaths.from_output_dir(output_dir)
    summary = collect_summary(
        output_dir=output_dir,
        experiment=args.experiment,
        mode=args.mode,
        model_name=args.model_name,
        baseline_file=args.baseline_file,
    )
    conclusion = build_conclusion(summary)
    (paths.reports / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (paths.reports / "conclusion.md").write_text(conclusion, encoding="utf-8")
    targets = [paths.reports]
    if args.summary_dir:
        summary_dir = Path(args.summary_dir)
        summary_dir.mkdir(parents=True, exist_ok=True)
        targets.append(summary_dir)
    for target in targets:
        (target / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (target / "conclusion.md").write_text(conclusion, encoding="utf-8")
    print(json.dumps({"summary": str(paths.reports / "summary.json"), "conclusion": str(paths.reports / "conclusion.md")}, indent=2))


if __name__ == "__main__":
    main()
