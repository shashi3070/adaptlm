from __future__ import annotations

import random
from dataclasses import dataclass

from adaptlm.data.schema import Example


@dataclass
class ReplayPool:
    name: str
    examples: list[Example]


class ReplayBuffer:
    """Separate replay pools with configurable mixture ratios."""

    def __init__(self, pools: dict[str, list[Example]], seed: int = 42):
        self.pools = {name: ReplayPool(name, list(exs)) for name, exs in pools.items()}
        self.rng = random.Random(seed)

    def sample_ratio(
        self, n_total: int, domain_ratio: float, general_ratio: float, previous_ratio: float
    ) -> list[Example]:
        if abs(domain_ratio + general_ratio + previous_ratio - 1.0) > 1e-6:
            raise ValueError("mixture ratios must sum to 1")
        out: list[Example] = []
        spec = [
            ("domain", domain_ratio),
            ("general", general_ratio),
            ("previous_domain", previous_ratio),
        ]
        for name, ratio in spec:
            k = int(round(n_total * ratio))
            pool = self.pools.get(name, ReplayPool(name, []))
            if not pool.examples:
                continue
            out.extend(self.rng.sample(pool.examples, min(k, len(pool.examples))))
        return out

    def available(self) -> dict[str, int]:
        return {name: len(p.examples) for name, p in self.pools.items()}
