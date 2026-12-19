from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

from adaptlm.data.ingestion import load_examples
from adaptlm.training.distributed import DistributedContext, print_hardware_report
from adaptlm.training.trainer import DDPTrainer
from adaptlm.utils.common import RunPaths, load_yaml, set_seed
from adaptlm.utils.config import ExperimentConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AdaptLM DDP training entrypoint (launch with torchrun)"
    )
    p.add_argument("--config", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--eval-file", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--model-name", default="")
    p.add_argument("--resume-from", default="")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--debug-all-ranks", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    raw = load_yaml(args.config)
    raw["output_dir"] = args.output_dir or raw.get("output_dir", "outputs/adaptlm")
    cfg = ExperimentConfig.from_dict(raw)
    if args.model_name:
        cfg.model_name = args.model_name
    if args.max_steps > 0:
        cfg.training.max_steps = args.max_steps
    if args.smoke_test:
        cfg.training.method = "full"
        cfg.training.max_seq_length = 64
        cfg.training.per_device_train_batch_size = 1
        cfg.training.gradient_accumulation_steps = 1
        cfg.training.dataloader_num_workers = 0
        cfg.training.fp16 = False
        cfg.training.bf16 = False
    set_seed(cfg.training.seed)
    ctx = DistributedContext.init(
        backend=cfg.distributed.backend, require_distributed=cfg.distributed.require_dual_gpu
    )
    if ctx.rank == 0:
        print_hardware_report()
        ctx.log(
            f"Parallelism: PyTorch DDP (data parallel); world_size={ctx.world_size}; backend={ctx.backend}; processes={ctx.world_size}"
        )
    paths = RunPaths.from_output_dir(cfg.output_dir)
    trainer = DDPTrainer(cfg, ctx)
    trainer.load_model(resume_from=args.resume_from or None)
    examples = load_examples(args.train_file, domain=cfg.domain)
    if args.smoke_test:
        examples = examples[:16]
    epochs = max(1, int(cfg.training.num_train_epochs))
    for epoch in range(epochs):
        metrics = trainer.train_epoch(examples, epoch)
        ctx.log(f"epoch_metrics={json.dumps(metrics)}", debug_all=args.debug_all_ranks)
        if cfg.training.max_steps > 0 and metrics.get("steps", 0) >= cfg.training.max_steps:
            break
    trainer.save_checkpoint(paths.checkpoints / "final", final=True)
    ctx.log("checkpoint saved (rank 0)")
    if args.eval_file:
        eval_examples = load_examples(args.eval_file, domain=cfg.domain)
        losses = trainer.compute_example_losses(eval_examples)
        if ctx.rank == 0:
            (paths.reports / "eval_losses.json").write_text(
                json.dumps(losses, indent=2), encoding="utf-8"
            )
    trainer.close()


if __name__ == "__main__":
    main()
