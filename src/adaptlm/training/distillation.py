from __future__ import annotations

import torch
import torch.nn.functional as F


class DistillationLoss:
    """Teacher-student KL on general replay examples; teacher is frozen original base model."""

    def __init__(self, weight: float = 0.1, temperature: float = 2.0):
        self.weight = float(weight)
        self.temperature = float(temperature)

    def __call__(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = self.temperature
        s = F.log_softmax(student_logits.float() / t, dim=-1)
        teach = F.log_softmax(teacher_logits.float() / t, dim=-1)
        kl = F.kl_div(s, teach, log_target=True, reduction="batchmean") * (t * t)
        if labels is not None:
            mask = labels != -100
            if mask.any():
                kl = kl * mask.float().mean()
        return self.weight * kl
