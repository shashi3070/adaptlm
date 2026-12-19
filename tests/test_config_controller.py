from __future__ import annotations

import pytest

from adaptlm.training.retention_controller import RetentionController
from adaptlm.utils.config import ExperimentConfig, ReplayConfig


def base_config() -> ReplayConfig:
    return ReplayConfig(
        enabled=True,
        initial_replay_ratio=0.15,
        max_replay_ratio=0.5,
        forgetting_threshold=0.02,
        patience=1,
    )


def test_retention_waits_then_reacts() -> None:
    c = RetentionController(base_config(), window=2)
    d1 = c.observe(0.6, 0.8, 0.85, 0.5)
    assert d1.action == "wait"
    d2 = c.observe(0.7, 0.80, 0.85, 0.4)
    assert d2.action in {"increase_replay_and_reduce_lr", "continue", "stop"}


def test_config_validation() -> None:
    raw = {
        "model_name": "tiny",
        "output_dir": "out",
        "training": {"per_device_train_batch_size": 1},
        "selection": {
            "weights": {
                "novelty": 0.2,
                "difficulty": 0.2,
                "diversity": 0.2,
                "quality": 0.25,
                "uncertainty": 0.15,
            }
        },
    }
    cfg = ExperimentConfig.from_dict(raw)
    assert cfg.name == "experiment"
    raw["continual_learning"] = {"initial_replay_ratio": 0.9, "previous_domain_ratio": 0.2}
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(raw)
