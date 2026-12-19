from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from adaptlm.data.ingestion import load_examples, save_examples
from adaptlm.training.distributed import print_hardware_report
from adaptlm.utils.common import RunPaths, load_yaml, save_json

PROJECT_DIR = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


def run_step(name: str, command: list[str], env: dict[str, str]) -> dict[str, Any]:
    print(f"\n[{name}] {' '.join(command)}")
    result = subprocess.run(command, cwd=PROJECT_DIR, env=env, check=False)
    entry = {"command": command, "returncode": result.returncode}
    print(f"[{name}] return code: {result.returncode}")
    return entry


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AdaptLM local verification suite")
    parser.add_argument("--config", default="configs/local_6gb.yaml")
    parser.add_argument("--output-dir", default="outputs/local_suite")
    parser.add_argument("--summary-dir", default="reports/local_suite")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--skip-adaptive", action="store_true")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    require(config_path.exists(), f"Missing config: {config_path}")
    raw = load_yaml(config_path)
    if args.model_name:
        raw["model_name"] = args.model_name
    raw["training"]["max_steps"] = args.max_steps
    raw["training"]["dataloader_num_workers"] = 0
    raw["selection"]["embedding_model"] = ""
    raw["controller"]["max_iterations"] = 1
    raw["controller"]["examples_per_iteration"] = 2
    data_paths = {name: resolve_path(value) for name, value in raw["data"].items()}
    for name, path in data_paths.items():
        require(path.exists(), f"Missing dataset for {name}: {path}")

    output_dir = resolve_path(args.output_dir)
    paths = RunPaths.from_output_dir(output_dir)
    prepared_dir = output_dir / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    effective_config = prepared_dir / "config.yaml"
    effective_config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    baseline_dir = output_dir / "baseline"
    adaptive_dir = output_dir / "adaptive"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_DIR / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["USE_HUB_KERNELS"] = "NO"

    hardware = print_hardware_report()
    save_json(paths.reports / "hardware.json", hardware)

    counts = {
        name: len(load_examples(path, domain=raw.get("domain", {}).get("name", "pharma")))
        for name, path in data_paths.items()
    }
    save_json(
        paths.reports / "data_manifest.json",
        {
            "source": "datasets/pharma_real",
            "config": str(config_path.relative_to(PROJECT_DIR)),
            "counts": counts,
            "files": {name: str(path) for name, path in data_paths.items()},
            "final_test_isolation": "final test used only by final evaluation",
        },
    )
    save_json(
        paths.reports / "run_metadata.json",
        {
            "config": str(config_path.relative_to(PROJECT_DIR)),
            "model_name": raw["model_name"],
            "mode": "compact_real_local",
            "max_steps": args.max_steps,
            "skip_adaptive": args.skip_adaptive,
        },
    )

    candidate_examples = load_examples(
        data_paths["synthetic_train"], domain=raw.get("domain", {}).get("name", "pharma")
    ) + load_examples(
        data_paths["verified_train"], domain=raw.get("domain", {}).get("name", "pharma")
    )
    candidate_file = prepared_dir / "candidates.jsonl"
    save_examples(candidate_file, candidate_examples)

    status: dict[str, Any] = {}
    baseline_cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts/evaluate.py"),
        "--config",
        str(effective_config),
        "--model-name",
        str(raw["model_name"]),
        "--test-file",
        str(data_paths["validation"]),
        "--general-file",
        str(data_paths["general_replay"]),
        "--output-dir",
        str(baseline_dir),
    ]
    status["baseline_evaluation"] = run_step("baseline_evaluation", baseline_cmd, env)
    require(status["baseline_evaluation"]["returncode"] == 0, "Baseline evaluation failed")
    baseline_report = baseline_dir / "reports/final_evaluation.json"
    require(baseline_report.exists(), "Baseline evaluation report missing")
    (paths.reports / "baseline_evaluation.json").write_text(
        baseline_report.read_text(encoding="utf-8"), encoding="utf-8"
    )

    train_cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts/train.py"),
        "--config",
        str(effective_config),
        "--train-file",
        str(data_paths["synthetic_train"]),
        "--eval-file",
        str(data_paths["validation"]),
        "--output-dir",
        str(output_dir),
        "--max-steps",
        str(args.max_steps),
    ]
    status["train"] = run_step("train", train_cmd, env)
    require(status["train"]["returncode"] == 0, "Training failed")

    final_checkpoint = paths.checkpoints / "final"
    if not args.skip_adaptive:
        adaptive_cmd = [
            sys.executable,
            str(PROJECT_DIR / "scripts/run_adaptive.py"),
            "--config",
            str(effective_config),
            "--train-file",
            str(candidate_file),
            "--domain-eval",
            str(data_paths["validation"]),
            "--general-eval",
            str(data_paths["general_replay"]),
            "--general-replay",
            str(data_paths["general_replay"]),
            "--output-dir",
            str(adaptive_dir),
            "--max-new-tokens",
            "16",
        ]
        status["adaptive"] = run_step("adaptive", adaptive_cmd, env)
        require(status["adaptive"]["returncode"] == 0, "Adaptive controller failed")
        adaptive_checkpoint = adaptive_dir / "checkpoints/final"
        if adaptive_checkpoint.exists():
            final_checkpoint = adaptive_checkpoint
            adaptive_report = adaptive_dir / "reports/adaptive_report.json"
            if adaptive_report.exists():
                (paths.reports / "adaptive_report.json").write_text(
                    adaptive_report.read_text(encoding="utf-8"), encoding="utf-8"
                )
    require(final_checkpoint.exists(), f"Missing checkpoint: {final_checkpoint}")

    final_cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts/evaluate.py"),
        "--config",
        str(effective_config),
        "--model-name",
        str(final_checkpoint),
        "--test-file",
        str(data_paths["test"]),
        "--real-file",
        str(data_paths["test"]),
        "--general-file",
        str(data_paths["general_replay"]),
        "--output-dir",
        str(output_dir),
        "--max-new-tokens",
        "16",
    ]
    status["final_evaluation"] = run_step("final_evaluation", final_cmd, env)
    require(status["final_evaluation"]["returncode"] == 0, "Final evaluation failed")
    save_json(paths.reports / "run_status.json", status)

    report_cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts/generate_report.py"),
        "--output-dir",
        str(output_dir),
        "--experiment",
        "local_compact_real",
    ]
    status["report"] = run_step("report", report_cmd, env)
    require(status["report"]["returncode"] == 0, "Report generation failed")

    conclusion_cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts/generate_conclusion.py"),
        "--output-dir",
        str(output_dir),
        "--summary-dir",
        str(resolve_path(args.summary_dir)),
        "--experiment",
        "local_compact_real",
        "--mode",
        "compact_real_local",
        "--model-name",
        str(raw["model_name"]),
    ]
    status["conclusion"] = run_step("conclusion", conclusion_cmd, env)
    require(status["conclusion"]["returncode"] == 0, "Conclusion generation failed")
    save_json(paths.reports / "run_status.json", status)
    print(json.dumps({"output_dir": str(output_dir), "conclusion": str(resolve_path(args.summary_dir) / "conclusion.md")}, indent=2))


if __name__ == "__main__":
    main()

