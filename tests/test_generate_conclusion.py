from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_conclusion import build_conclusion, collect_summary


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def test_conclusion_uses_generated_artifacts(tmp_path: Path) -> None:
    write_json(
        tmp_path / "reports/baseline_evaluation.json",
        {"domain": {"exact_match": 0.0, "semantic": 0.1}, "general": {"exact_match": 0.0}},
    )
    write_json(
        tmp_path / "reports/final_evaluation.json",
        {"domain": {"exact_match": 0.5, "semantic": 0.7}, "general": {"exact_match": 0.2}},
    )
    write_json(
        tmp_path / "adaptive/reports/adaptive_report.json",
        {
            "selected_total": 3,
            "initial_domain": {"exact_match": 0.0},
            "final_domain": 0.5,
            "initial_general": {"exact_match": 0.0},
            "final_general": 0.2,
            "total_seconds": 1.25,
            "iterations": [{"decision": "warmup", "replay_ratio": 0.15}],
        },
    )
    write_json(tmp_path / "reports/hardware.json", {"cuda_available": True, "gpu_count": 1, "gpus": [{"name": "RTX 3050"}]})
    write_json(tmp_path / "reports/run_status.json", {"train": {"returncode": 0}, "final_evaluation": {"returncode": 0}})
    write_json(tmp_path / "reports/data_manifest.json", {"counts": {"test_real": 16}})

    summary = collect_summary(tmp_path, "unit_test", "compact_real_local", "tiny-model")
    conclusion = build_conclusion(summary)

    assert summary["baseline_metrics"]["domain.semantic"] == 0.1
    assert summary["final_metrics"]["domain.exact_match"] == 0.5
    assert summary["deltas"]["domain.semantic"] == 0.6
    assert summary["adaptive"]["selected_total"] == 3
    assert "RTX 3050" in conclusion
    assert "0.500000" in conclusion
    assert "execution report, not a confirmed research result" in conclusion
