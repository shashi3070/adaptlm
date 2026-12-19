from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from adaptlm.utils.config import ReplayConfig


@dataclass
class RetentionDecision:
    action: str
    replay_ratio: float
    learning_rate_scale: float
    reason: str
    patience_used: int = 0


class RetentionController:
    """Smoothed forgetting monitor with patience; no reaction to single noisy evaluation."""

    def __init__(self, config: ReplayConfig, window: int = 3):
        self.config = config
        self.history: deque[dict[str, float]] = deque(maxlen=window)
        self.current_replay = config.initial_replay_ratio
        self.lr_scale = 1.0
        self.misses = 0

    def observe(
        self, domain_score: float, general_score: float, baseline_general: float, train_loss: float
    ) -> RetentionDecision:
        self.history.append(
            {
                "domain": float(domain_score),
                "general": float(general_score),
                "loss": float(train_loss),
            }
        )
        if len(self.history) < self.history.maxlen:
            return RetentionDecision(
                "wait", self.current_replay, self.lr_scale, "warming_up", len(self.history)
            )
        avg = {
            k: sum(h[k] for h in self.history) / len(self.history)
            for k in ("domain", "general", "loss")
        }
        forgetting = baseline_general - avg["general"]
        if forgetting > self.config.forgetting_threshold:
            self.misses += 1
            if self.misses >= self.config.patience:
                self.current_replay = min(
                    self.current_replay + self.config.replay_step, self.config.max_replay_ratio
                )
                self.lr_scale = max(self.lr_scale * 0.8, 0.25)
                self.misses = 0
                return RetentionDecision(
                    "increase_replay_and_reduce_lr",
                    self.current_replay,
                    self.lr_scale,
                    f"smoothed_general_forgetting={forgetting:.4f}",
                    self.config.patience,
                )
            return RetentionDecision(
                "wait",
                self.current_replay,
                self.lr_scale,
                f"forgetting={forgetting:.4f} below patience",
                self.misses,
            )
        self.misses = 0
        min_improvement = float(getattr(self.config, "min_domain_improvement", 0.0))
        if len(self.history) >= 2:
            domain_delta = avg["domain"] - self.history[0]["domain"]
            if domain_delta <= min_improvement:
                return RetentionDecision(
                    "stop", self.current_replay, self.lr_scale, "domain_plateau", 0
                )
        return RetentionDecision("continue", self.current_replay, self.lr_scale, "stable", 0)
