from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch

from adaptlm.controller.adaptive_controller import AdaptiveController
from adaptlm.data.ingestion import load_examples
from adaptlm.data.schema import Example
from adaptlm.monitoring.experiment_logger import ExperimentLogger
from adaptlm.selection.information_scorer import InformationScorer
from adaptlm.training.distributed import DistributedContext, print_hardware_report
from adaptlm.training.replay_buffer import ReplayBuffer
from adaptlm.training.trainer import DDPTrainer
from adaptlm.utils.common import RunPaths, load_yaml, set_seed
from adaptlm.utils.config import ExperimentConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the full AdaptLM adaptive controller")
    p.add_argument("--config", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--domain-eval", required=True)
    p.add_argument("--general-eval", default="")
    p.add_argument("--real-eval", default="")
    p.add_argument("--general-replay", default="")
    p.add_argument("--previous-domain-replay", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--model-name", default="")
    p.add_argument("--resume-from", default="")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--smoke-test", action="store_true")
    return p


def load_optional(path: str, domain: str) -> list[Example]:
    return load_examples(path, domain=domain) if path and Path(path).exists() else []


def main() -> None:
    args = build_parser().parse_args()
    raw = load_yaml(args.config)
    raw["output_dir"] = args.output_dir or raw.get("output_dir", "outputs/adaptlm_adaptive")
    if args.model_name:
        raw["model_name"] = args.model_name
    if args.smoke_test:
        raw["training"]["method"] = "full"
        raw["training"]["max_seq_length"] = 64
        raw["training"]["per_device_train_batch_size"] = 1
        raw["training"]["gradient_accumulation_steps"] = 1
        raw["training"]["dataloader_num_workers"] = 0
        raw["training"]["fp16"] = False
        raw["training"]["bf16"] = False
        raw["selection"]["embedding_model"] = ""
        raw.setdefault("controller", {})["max_iterations"] = 1
        raw["controller"]["examples_per_iteration"] = 2
    cfg = ExperimentConfig.from_dict(raw)
    set_seed(cfg.training.seed)
    ctx = DistributedContext.init(
        backend=cfg.distributed.backend,
        require_distributed=cfg.distributed.require_dual_gpu,
    )
    if ctx.rank == 0:
        print_hardware_report()
    paths = RunPaths.from_output_dir(cfg.output_dir)
    trainer = DDPTrainer(cfg, ctx)
    trainer.load_model(resume_from=args.resume_from or None)
    assert trainer.tokenizer is not None
    tokenizer = trainer.tokenizer
    tokenizer.padding_side = "left"

    candidates = load_examples(args.train_file, domain=cfg.domain)
    domain_eval = load_examples(args.domain_eval, domain=cfg.domain)
    general_eval = load_optional(args.general_eval, "general")
    real_eval = load_optional(args.real_eval, cfg.domain)
    if args.smoke_test:
        candidates = candidates[:8]
        domain_eval = domain_eval[:3]
        general_eval = general_eval[:3]
        real_eval = real_eval[:3]

    def predictor(examples: list[Example]) -> dict[str, str]:
        unwrapped = trainer._unwrap()
        unwrapped.eval()
        outputs: dict[str, str] = {}
        with torch.no_grad():
            for ex in examples:
                encoded = tokenizer(ex.input, return_tensors="pt").to(trainer.device)
                generated = unwrapped.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                text = tokenizer.decode(
                    generated[0][encoded["input_ids"].shape[-1] :],
                    skip_special_tokens=True,
                ).strip()
                outputs[ex.example_id] = text
        return outputs

    epoch_counter = {"value": 0}

    def train_callback(examples: list[Example]) -> dict[str, float]:
        epoch_counter["value"] += 1
        return trainer.train_epoch(examples, epoch_counter["value"])

    replay = ReplayBuffer(
        {
            "domain": candidates,
            "general": load_optional(args.general_replay, "general"),
            "previous_domain": load_optional(args.previous_domain_replay, "general"),
        },
        seed=cfg.training.seed,
    )
    controller = AdaptiveController(
        cfg=cfg,
        candidate_examples=candidates,
        domain_eval=domain_eval,
        general_eval=general_eval,
        real_eval=real_eval,
        replay_buffer=replay,
        scorer=InformationScorer(cfg.selection),
        predictor=predictor,
        trainer=train_callback,
        logger=ExperimentLogger(cfg.output_dir, rank=ctx.rank),
        paths=paths,
    )
    report = controller.run()
    trainer.save_checkpoint(paths.checkpoints / "final", final=True)
    if ctx.rank == 0:
        (paths.reports / "adaptive_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        print(json.dumps({"selected_total": report["selected_total"], "iterations": len(report["iterations"])}, indent=2))
    trainer.close()


if __name__ == "__main__":
    main()
