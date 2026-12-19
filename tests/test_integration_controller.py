from __future__ import annotations

from adaptlm.controller.adaptive_controller import AdaptiveController
from adaptlm.data.schema import Example
from adaptlm.monitoring.experiment_logger import ExperimentLogger
from adaptlm.selection.information_scorer import InformationScorer
from adaptlm.training.replay_buffer import ReplayBuffer
from adaptlm.utils.common import RunPaths
from adaptlm.utils.config import ExperimentConfig


def test_adaptive_controller_iterates_and_logs(tmp_path) -> None:
    raw = {
        "name": "integration_smoke",
        "model_name": "tiny",
        "output_dir": str(tmp_path),
        "selection": {"strategy": "quality_only", "embedding_model": ""},
        "controller": {
            "max_iterations": 2,
            "examples_per_iteration": 2,
            "stop_on_no_improvement": False,
        },
    }
    cfg = ExperimentConfig.from_dict(raw)
    exs = [
        Example(
            input=f"abbr: t{i}",
            target=f"term {i}",
            example_id=f"e{i}",
            category="drug",
            source="verified",
            quality=1.0,
            domain="pharma",
        )
        for i in range(8)
    ]
    scorer = InformationScorer(cfg.selection)
    replay = ReplayBuffer({"domain": exs[:4], "general": exs[:2], "previous_domain": exs[:2]})
    logger = ExperimentLogger(tmp_path, rank=0)
    controller = AdaptiveController(
        cfg=cfg,
        candidate_examples=exs,
        domain_eval=exs[:4],
        general_eval=exs[:2],
        real_eval=exs[4:],
        replay_buffer=replay,
        scorer=scorer,
        predictor=lambda xs: {x.example_id: x.target for x in xs},
        trainer=lambda xs: {"loss": 0.1, "steps": 1, "seconds": 0.01},
        logger=logger,
        paths=RunPaths.from_output_dir(tmp_path),
    )
    report = controller.run()
    assert report["selected_total"] == 4
    assert len(report["iterations"]) == 2
    assert (tmp_path / "logs/events.jsonl").exists()
    assert (tmp_path / "logs/experiment_report.json").exists()


def test_adaptive_controller_stops_when_candidates_exhausted(tmp_path) -> None:
    raw = {
        "name": "exhaustion_smoke",
        "model_name": "tiny",
        "output_dir": str(tmp_path),
        "selection": {"strategy": "quality_only", "embedding_model": ""},
        "controller": {
            "max_iterations": 3,
            "examples_per_iteration": 4,
            "stop_on_no_improvement": False,
        },
    }
    cfg = ExperimentConfig.from_dict(raw)
    exs = [
        Example(
            input=f"abbr: t{i}",
            target=f"term {i}",
            example_id=f"e{i}",
            category="drug",
            source="verified",
            quality=1.0,
            domain="pharma",
        )
        for i in range(4)
    ]
    scorer = InformationScorer(cfg.selection)
    replay = ReplayBuffer({"domain": exs, "general": exs[:2], "previous_domain": exs[:2]})
    logger = ExperimentLogger(tmp_path, rank=0)
    trainer_calls: list[list[Example]] = []
    controller = AdaptiveController(
        cfg=cfg,
        candidate_examples=exs,
        domain_eval=exs[:2],
        general_eval=exs[:2],
        real_eval=[],
        replay_buffer=replay,
        scorer=scorer,
        predictor=lambda xs: {x.example_id: x.target for x in xs},
        trainer=lambda xs: trainer_calls.append(xs) or {"loss": 0.1, "steps": 1, "seconds": 0.01},
        logger=logger,
        paths=RunPaths.from_output_dir(tmp_path),
    )
    report = controller.run()
    assert report["selected_total"] == 4
    assert len(report["iterations"]) == 1
    assert len(trainer_calls) == 1
    assert all(call for call in trainer_calls)
