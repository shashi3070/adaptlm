from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from adaptlm.data.schema import Example
from adaptlm.monitoring.experiment_logger import ExperimentLogger
from adaptlm.selection.information_scorer import InformationScorer, ScoreBundle
from adaptlm.training.replay_buffer import ReplayBuffer
from adaptlm.training.retention_controller import RetentionController
from adaptlm.utils.common import RunPaths, save_jsonl, set_seed
from adaptlm.utils.config import ExperimentConfig
from adaptlm.validation.domain_evaluator import EvalResult, evaluate_predictions
from adaptlm.validation.error_analyzer import ErrorAnalyzer
from adaptlm.validation.forgetting import ForgettingMetrics

Predictor = Callable[[list[Example]], dict[str, str]]
TrainerCallback = Callable[[list[Example]], dict[str, float]]


@dataclass
class IterationRecord:
    iteration: int
    selected_ids: list[str]
    strategy: str
    replay_ratio: float
    learning_rate: float
    train_steps: int
    domain_score: float
    general_score: float
    forgetting: ForgettingMetrics | None
    gpu_stats: list[dict[str, Any]] = field(default_factory=list)
    compute_seconds: float = 0.0
    decision: str = ""


class AdaptiveController:
    """Feedback-driven loop implementing measurable policy for the conceptual objective.

    J_proxy = domain_improvement - lambda*general_forgetting - mu*cost_per_example.
    Decisions are logged; no claim that continuous J is directly optimized.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        candidate_examples: list[Example],
        domain_eval: list[Example],
        general_eval: list[Example],
        real_eval: list[Example],
        replay_buffer: ReplayBuffer,
        scorer: InformationScorer,
        predictor: Predictor,
        trainer: TrainerCallback,
        logger: ExperimentLogger,
        paths: RunPaths | None = None,
    ):
        self.cfg = cfg
        self.candidates = candidate_examples
        self.domain_eval = domain_eval
        self.general_eval = general_eval
        self.real_eval = real_eval
        self.replay = replay_buffer
        self.scorer = scorer
        self.predictor = predictor
        self.trainer = trainer
        self.logger = logger
        self.paths = paths or RunPaths.from_output_dir(cfg.output_dir)
        self.retention = RetentionController(cfg.replay)
        self.analyzer = ErrorAnalyzer()
        self.selected: list[Example] = []
        self.records: list[IterationRecord] = []

    def _eval(self, examples: list[Example]) -> EvalResult:
        return evaluate_predictions(self.predictor(examples), examples)

    def run(self) -> dict[str, Any]:
        set_seed(self.cfg.training.seed)
        start = time.monotonic()
        initial_domain = self._eval(self.domain_eval)
        initial_general = self._eval(self.general_eval)
        self.logger.log(
            "initial_evaluation", domain=initial_domain.metrics, general=initial_general.metrics
        )
        base_general = initial_general.metrics["exact_match"]
        prev_domain = initial_domain.metrics["exact_match"]

        for it in range(self.cfg.controller.max_iterations):
            t0 = time.monotonic()
            available = [
                e
                for e in self.candidates
                if e.example_id not in {s.example_id for s in self.selected}
            ]
            if not available:
                self.logger.log("iteration_stopped", iteration=it, reason="no_candidates")
                break
            bundle: ScoreBundle = self.scorer.score(available, self.selected)
            chosen = self.scorer.select(
                available, self.cfg.controller.examples_per_iteration, bundle
            )
            if not chosen:
                self.logger.log("iteration_stopped", iteration=it, reason="no_selection")
                break
            self.selected.extend(chosen)
            save_jsonl(
                self.paths.reports / f"selected_iter_{it}.jsonl", [e.to_dict() for e in chosen]
            )
            self.logger.write_json(f"selection_scores_iter_{it}.json", bundle.combined)

            replay_ratio = self.retention.current_replay if self.cfg.replay.enabled else 0.0
            prev_ratio = self.cfg.replay.previous_domain_ratio if self.cfg.replay.enabled else 0.0
            domain_ratio = max(0.0, 1.0 - replay_ratio - prev_ratio)
            mix = self.replay.sample_ratio(len(chosen), domain_ratio, replay_ratio, prev_ratio)
            train_metrics = self.trainer(mix)

            domain = self._eval(self.domain_eval)
            general = self._eval(self.general_eval)
            real = self._eval(self.real_eval) if self.real_eval else None
            forgetting = ForgettingMetrics.compute(base_general, general.metrics["exact_match"])
            dec = self.retention.observe(
                domain_score=domain.metrics["exact_match"],
                general_score=general.metrics["exact_match"],
                baseline_general=base_general,
                train_loss=train_metrics.get("loss", 0.0),
            )
            proxy = (
                (domain.metrics["exact_match"] - prev_domain)
                - self.cfg.controller.lambda_forgetting * forgetting.absolute
                - self.cfg.controller.mu_cost * train_metrics.get("seconds", 0.0) / max(len(mix), 1)
            )
            decision = dec.action
            if self.cfg.controller.stop_on_no_improvement and proxy <= 0 and it > 0:
                decision = "stop_no_positive_proxy"
            rec = IterationRecord(
                iteration=it,
                selected_ids=[e.example_id for e in chosen],
                strategy=self.cfg.selection.strategy,
                replay_ratio=replay_ratio,
                learning_rate=self.cfg.training.learning_rate * dec.learning_rate_scale,
                train_steps=int(train_metrics.get("steps", 0)),
                domain_score=domain.metrics["exact_match"],
                general_score=general.metrics["exact_match"],
                forgetting=forgetting,
                compute_seconds=time.monotonic() - t0,
                decision=decision,
            )
            self.records.append(rec)
            self.logger.log(
                "iteration",
                iteration=it,
                selected=len(chosen),
                replay_ratio=replay_ratio,
                proxy=proxy,
                domain=domain.metrics,
                general=general.metrics,
                real=real.metrics if real else None,
                forgetting=forgetting.__dict__,
                decision=decision,
            )
            analysis = self.analyzer.analyze(domain)
            self.logger.log("error_analysis", iteration=it, **analysis)
            if decision.startswith("stop"):
                break
            prev_domain = domain.metrics["exact_match"]

        report = {
            "experiment": self.cfg.name,
            "initial_domain": initial_domain.metrics,
            "initial_general": initial_general.metrics,
            "final_domain": self.records[-1].domain_score
            if self.records
            else initial_domain.metrics["exact_match"],
            "final_general": self.records[-1].general_score if self.records else base_general,
            "iterations": [r.__dict__ for r in self.records],
            "selected_total": len(self.selected),
            "total_seconds": time.monotonic() - start,
        }
        self.logger.write_json("experiment_report.json", report)
        return report
