from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from adaptlm.training.distributed import DistributedContext


@dataclass
class GPUStats:
    rank: int
    local_rank: int
    world_size: int
    device: str
    allocated_gb: float = 0.0
    reserved_gb: float = 0.0
    gpu_util_percent: int | None = None
    batch_size_per_gpu: int = 0
    effective_global_batch_size: int = 0
    step: int = 0
    steps_per_second: float = 0.0
    throughput_examples_per_second: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GPUMonitor:
    def __init__(self, context: DistributedContext, enabled: bool = True):
        self.context = context
        self.enabled = enabled
        self.history: list[GPUStats] = []
        self._last_t = time.monotonic()
        self._last_step = 0

    def sample(
        self,
        step: int,
        batch_size_per_gpu: int,
        gradient_accumulation_steps: int,
        device: Any,
    ) -> GPUStats:
        now = time.monotonic()
        allocated = reserved = 0.0
        if self.enabled and device is not None and str(device).startswith("cuda"):
            import torch

            idx = device.index if device.index is not None else self.context.local_rank
            allocated = torch.cuda.memory_allocated(idx) / (1024**3)
            reserved = torch.cuda.memory_reserved(idx) / (1024**3)
        dt = max(now - self._last_t, 1e-9)
        dstep = max(step - self._last_step, 0)
        eff = batch_size_per_gpu * self.context.world_size * gradient_accumulation_steps
        stats = GPUStats(
            rank=self.context.rank,
            local_rank=self.context.local_rank,
            world_size=self.context.world_size,
            device=str(device),
            allocated_gb=round(allocated, 4),
            reserved_gb=round(reserved, 4),
            batch_size_per_gpu=batch_size_per_gpu,
            effective_global_batch_size=eff,
            step=step,
            steps_per_second=round(dstep / dt, 3) if dstep else 0.0,
            throughput_examples_per_second=round(dstep * eff / dt, 3) if dstep else 0.0,
            timestamp=now,
        )
        self._last_t, self._last_step = now, step
        self.history.append(stats)
        return stats
