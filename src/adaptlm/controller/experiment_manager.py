from __future__ import annotations

from typing import Any

from adaptlm.controller.adaptive_controller import AdaptiveController
from adaptlm.utils.common import RunPaths, save_json, set_seed


class ExperimentManager:
    """Runs ablation experiments with controlled budgets and seeds."""

    def run_suite(
        self,
        builder: Any,
        experiments: list[dict[str, Any]],
        seeds: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        seeds = seeds or [builder.cfg.training.seed]
        results = []
        for exp in experiments:
            for seed in seeds:
                set_seed(seed)
                cfg = builder.build(exp, seed)
                controller: AdaptiveController = builder.make_controller(cfg)
                res = controller.run()
                res["seed"] = seed
                res["config"] = {
                    "name": cfg.name,
                    "strategy": cfg.selection.strategy,
                    "method": cfg.training.method,
                    "replay": cfg.replay.__dict__,
                }
                paths = RunPaths.from_output_dir(cfg.output_dir)
                save_json(paths.reports / "result.json", res)
                results.append(res)
        return results
