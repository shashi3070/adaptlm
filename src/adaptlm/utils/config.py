from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass
class SelectionWeights:
    novelty: float = 0.20
    difficulty: float = 0.20
    diversity: float = 0.20
    quality: float = 0.25
    uncertainty: float = 0.15

    def normalized(self) -> "SelectionWeights":
        total = self.novelty + self.difficulty + self.diversity + self.quality + self.uncertainty
        _require(total > 0, "Selection weights sum must be > 0")
        return SelectionWeights(
            novelty=self.novelty / total,
            difficulty=self.difficulty / total,
            diversity=self.diversity / total,
            quality=self.quality / total,
            uncertainty=self.uncertainty / total,
        )


@dataclass
class SelectionConfig:
    strategy: str = "information_guided"
    weights: SelectionWeights = field(default_factory=SelectionWeights)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_candidates_for_embeddings: int = 50000
    diversity_clusters: int = 12
    difficulty_loss_cap: float = 20.0


@dataclass
class TrainingConfig:
    method: str = "lora"
    learning_rate: float = 1e-4
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 256
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 100
    save_total_limit: int = 2
    bf16: bool = False
    fp16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    dataloader_num_workers: int = 2
    lr_scheduler_type: str = "cosine"


@dataclass
class ReplayConfig:
    enabled: bool = True
    initial_replay_ratio: float = 0.15
    previous_domain_ratio: float = 0.10
    adaptive: bool = True
    min_replay_ratio: float = 0.05
    max_replay_ratio: float = 0.50
    replay_step: float = 0.05
    forgetting_threshold: float = 0.02
    patience: int = 2
    distillation_enabled: bool = False
    distillation_weight: float = 0.1


@dataclass
class DistributedConfig:
    backend: str = "nccl"
    require_dual_gpu: bool = False
    find_unused_parameters: bool = False


@dataclass
class ControllerConfig:
    max_iterations: int = 3
    examples_per_iteration: int = 1000
    stop_on_no_improvement: bool = True
    min_domain_improvement: float = 0.001
    lambda_forgetting: float = 1.0
    mu_cost: float = 0.0


@dataclass
class ExperimentConfig:
    name: str
    model_name: str
    output_dir: str
    domain: str = "pharma"
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    data: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    logging: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "ExperimentConfig":
        sel_raw = raw.get("selection", {})
        weights = SelectionWeights(**sel_raw.get("weights", sel_raw.get("weight", {})))
        selection = SelectionConfig(
            strategy=sel_raw.get("strategy", "information_guided"),
            weights=weights,
            embedding_model=sel_raw.get("embedding_model", SelectionConfig.embedding_model),
            max_candidates_for_embeddings=sel_raw.get("max_candidates_for_embeddings", 50000),
            diversity_clusters=sel_raw.get("diversity_clusters", 12),
            difficulty_loss_cap=sel_raw.get("difficulty_loss_cap", 20.0),
        )
        training = TrainingConfig(**raw.get("training", {}))
        replay = ReplayConfig(**raw.get("replay", raw.get("continual_learning", {})))
        distributed = DistributedConfig(**raw.get("distributed", {}))
        controller = ControllerConfig(**raw.get("controller", {}))
        model_raw = raw.get("model", {})
        model_name = raw.get("model_name")
        if model_name is None:
            if isinstance(model_raw, str):
                model_name = model_raw
            elif isinstance(model_raw, dict):
                model_name = model_raw.get("name")
        domain_raw = raw.get("domain", "pharma")
        domain_name = domain_raw.get("name", "pharma") if isinstance(domain_raw, dict) else str(domain_raw)
        cfg = ExperimentConfig(
            name=raw.get("name", "experiment"),
            model_name=model_name,
            output_dir=raw.get("output_dir", "outputs/experiment"),
            domain=domain_name,
            selection=selection,
            training=training,
            replay=replay,
            distributed=distributed,
            controller=controller,
            data=raw.get("data", {}),
            evaluation=raw.get("evaluation", {}),
            logging=raw.get("logging", {}),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(bool(self.model_name), "model_name is required")
        _require(
            self.training.per_device_train_batch_size > 0, "per_device_train_batch_size must be > 0"
        )
        _require(
            self.training.gradient_accumulation_steps > 0, "gradient_accumulation_steps must be > 0"
        )
        _require(self.training.max_seq_length > 0, "max_seq_length must be > 0")
        _require(
            0 <= self.replay.initial_replay_ratio <= 1, "initial_replay_ratio must be in [0,1]"
        )
        _require(
            0 <= self.replay.previous_domain_ratio <= 1, "previous_domain_ratio must be in [0,1]"
        )
        _require(
            self.replay.initial_replay_ratio + self.replay.previous_domain_ratio < 1,
            "replay ratios must leave room for domain data",
        )
        _require(self.controller.examples_per_iteration > 0, "examples_per_iteration must be > 0")
        w = self.selection.weights.normalized()
        _require(
            abs(sum([w.novelty, w.difficulty, w.diversity, w.quality, w.uncertainty]) - 1.0) < 1e-6,
            "weights must normalize",
        )
