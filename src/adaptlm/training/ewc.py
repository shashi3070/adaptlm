from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn


@dataclass
class EWCConfig:
    enabled: bool = False
    fisher_samples: int = 200
    lambda_ewc: float = 0.1
    max_params: int = 100000


class EWC:
    """Diagonal EWC approximation with capped parameter count for practical memory use.

    Only enable after measuring Fisher memory; LoRA params are usually fallback target.
    """

    def __init__(self, config: EWCConfig):
        self.config = config
        self.params: dict[str, torch.Tensor] = {}
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}

    def estimate_fisher(
        self, model: nn.Module, batches: Iterable[dict[str, torch.Tensor]], device: torch.device
    ) -> None:
        if not self.config.enabled:
            return
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        named = named[: self.config.max_params]
        self.params = {n: p for n, p in named}
        self.anchor = {n: p.detach().clone().to("cpu") for n, p in named}
        self.fisher = {n: torch.zeros_like(p, device="cpu") for n, p in named}
        model.eval()
        for batch in batches:
            model.zero_grad(set_to_none=True)
            out = model(**{k: v.to(device) for k, v in batch.items() if k != "example_ids"})
            out.loss.backward()
            for n, p in named:
                if p.grad is not None:
                    self.fisher[n] += p.grad.detach().float().cpu() ** 2
            del batch
        for n in self.fisher:
            self.fisher[n] /= max(self.config.fisher_samples, 1)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.config.enabled or not self.fisher:
            return torch.tensor(0.0)
        total = torch.tensor(0.0)
        for n, p in model.named_parameters():
            if n in self.fisher:
                f = self.fisher[n].to(p.device)
                a = self.anchor[n].to(p.device)
                total = total + (f * (p.float() - a.float()) ** 2).sum()
        return self.config.lambda_ewc * total
