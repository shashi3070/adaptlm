from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from adaptlm.data.schema import Example
from adaptlm.monitoring.experiment_logger import ExperimentLogger
from adaptlm.monitoring.gpu_monitor import GPUMonitor
from adaptlm.training.distributed import DistributedContext
from adaptlm.utils.config import ExperimentConfig


class TextDataset(Dataset):
    def __init__(
        self, examples: list[Example], tokenizer: PreTrainedTokenizerBase, max_length: int
    ):
        self.rows: list[dict[str, Any]] = []
        for ex in examples:
            prompt = ex.input
            target = ex.target
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [
                tokenizer.eos_token_id
            ]
            ids = (p_ids + t_ids)[:max_length]
            if len(ids) < 2:
                continue
            prompt_len = min(len(p_ids), len(ids) - 1)
            labels = [-100] * prompt_len + ids[prompt_len:]
            self.rows.append({"input_ids": ids, "labels": labels, "example_id": ex.example_id})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.rows[i]


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        ids, labels, attn = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            attn.append([1] * len(x["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "example_ids": [x["example_id"] for x in batch],
        }


def make_dataloader(
    examples: list[Example],
    tokenizer: PreTrainedTokenizerBase,
    cfg: ExperimentConfig,
    ctx: DistributedContext,
    shuffle: bool = True,
) -> tuple[DataLoader, DistributedSampler | None]:
    ds = TextDataset(examples, tokenizer, cfg.training.max_seq_length)
    sampler: DistributedSampler | None = None
    if ctx.initialized:
        sampler = DistributedSampler(
            ds, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=shuffle, seed=cfg.training.seed
        )
    loader = DataLoader(
        ds,
        batch_size=cfg.training.per_device_train_batch_size,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        collate_fn=Collator(tokenizer.pad_token_id or tokenizer.eos_token_id),
        num_workers=cfg.training.dataloader_num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return loader, sampler


class DDPTrainer:
    """Vanilla DDP trainer with gradient accumulation, AMP, checkpointing and health telemetry.

    Parallelism: PyTorch DDP (data parallelism). One process/GPU, full model replica per GPU,
    gradients all-reduced, no model sharding/device_map auto.
    """

    def __init__(
        self, cfg: ExperimentConfig, ctx: DistributedContext, logger: ExperimentLogger | None = None
    ):
        self.cfg = cfg
        self.ctx = ctx
        self.logger = logger or ExperimentLogger(cfg.output_dir, rank=ctx.rank)
        self.device = torch.device(
            f"cuda:{ctx.local_rank}"
            if torch.cuda.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.monitor = GPUMonitor(ctx, enabled=torch.cuda.is_available())
        self.model: nn.Module | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.optimizer: torch.optim.Optimizer | None = None

    def load_model(self, model_name: str | None = None, resume_from: str | None = None) -> None:
        name = model_name or self.cfg.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = (
            torch.bfloat16
            if self.cfg.training.bf16
            else (
                torch.float16
                if self.cfg.training.fp16 and torch.cuda.is_available()
                else torch.float32
            )
        )
        checkpoint = resume_from or name
        adapter_config = Path(checkpoint) / "adapter_config.json" if resume_from else None
        if adapter_config is not None and adapter_config.exists():
            base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
            from peft import PeftModel

            base = PeftModel.from_pretrained(base, checkpoint, is_trainable=True)
        else:
            base = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype)
        if self.cfg.training.gradient_checkpointing and hasattr(
            base, "gradient_checkpointing_enable"
        ):
            base.gradient_checkpointing_enable()
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()
        if self.cfg.training.method in ("lora", "qlora"):
            try:
                from peft import LoraConfig, TaskType, get_peft_model

                lora = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    bias="none",
                )
                if self.cfg.training.method == "qlora":
                    self.ctx.log(
                        "QLoRA requested. Verify bitsandbytes+DDP compatibility on this host; falling back to BF16/FP16 LoRA if quantization init fails.",
                        True,
                    )
                    try:
                        from transformers import BitsAndBytesConfig

                        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype)
                        base = AutoModelForCausalLM.from_pretrained(
                            checkpoint, quantization_config=quant
                        )
                    except Exception as e:
                        self.ctx.log(
                            f"Quantization unavailable ({e}); using non-quantized LoRA with DDP.",
                            True,
                        )
                base = get_peft_model(base, lora)
                base.print_trainable_parameters() if self.ctx.rank == 0 else None
            except Exception as e:
                raise RuntimeError(f"LoRA initialization failed: {e}") from e
        self.model = base.to(self.device)
        if self.ctx.initialized:
            from torch.nn.parallel import DistributedDataParallel as DDP

            find_unused = self.cfg.distributed.find_unused_parameters
            if self.device.type == "cuda":
                self.model = DDP(
                    self.model,
                    device_ids=[self.device.index],
                    output_device=self.device.index,
                    find_unused_parameters=find_unused,
                )
            else:
                self.model = DDP(self.model, find_unused_parameters=find_unused)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params,
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )

    def _unwrap(self) -> nn.Module:
        assert self.model is not None
        return (
            self.model.module
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
            else self.model
        )

    def train_epoch(self, examples: list[Example], epoch: int) -> dict[str, float]:
        assert self.model is not None and self.tokenizer is not None and self.optimizer is not None
        self.model.train()
        loader, sampler = make_dataloader(
            examples, self.tokenizer, self.cfg, self.ctx, shuffle=True
        )
        if sampler is not None:
            sampler.set_epoch(epoch)
        accum = self.cfg.training.gradient_accumulation_steps
        max_steps = self.cfg.training.max_steps
        use_amp = self.device.type == "cuda" and (self.cfg.training.fp16 or self.cfg.training.bf16)
        amp_dtype = torch.bfloat16 if self.cfg.training.bf16 else torch.float16
        total_loss, n_batches, started = 0.0, 0, time.monotonic()
        step, micro_i = 0, -1
        for micro_i, batch in enumerate(loader):
            batch = {
                k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = out.loss / accum
            loss.backward()
            total_loss += float(out.loss.detach())
            n_batches += 1
            if (micro_i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % max(self.cfg.training.logging_steps, 1) == 0:
                    stats = self.monitor.sample(
                        step=step,
                        batch_size_per_gpu=self.cfg.training.per_device_train_batch_size,
                        gradient_accumulation_steps=accum,
                        device=self.device,
                    )
                    self.ctx.log(
                        f"step={step} loss={total_loss / max(n_batches, 1):.4f} "
                        f"gpu={stats.device} rank={stats.rank}/{stats.world_size} "
                        f"alloc={stats.allocated_gb:.2f}GB reserved={stats.reserved_gb:.2f}GB "
                        f"bs/gpu={stats.batch_size_per_gpu} global_bs={stats.effective_global_batch_size} "
                        f"steps/s={stats.steps_per_second:.3f}吞吐={stats.throughput_examples_per_second:.1f} ex/s",
                        True,
                    )
                    self.logger.log("gpu_healthcheck", **stats.to_dict())
                if max_steps > 0 and step >= max_steps:
                    break
            if max_steps > 0 and step >= max_steps:
                break
        if micro_i >= 0 and (max_steps <= 0 or step < max_steps) and (micro_i + 1) % accum != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        elapsed = time.monotonic() - started
        return {
            "epoch": epoch,
            "loss": total_loss / max(n_batches, 1),
            "seconds": elapsed,
            "steps": step,
        }

    def compute_example_losses(self, examples: list[Example]) -> dict[str, float]:
        """Mean target NLL per example for difficulty scoring (no gradients)."""
        assert self.model is not None and self.tokenizer is not None
        self.model.eval()
        loader, _ = make_dataloader(examples, self.tokenizer, self.cfg, self.ctx, shuffle=False)
        losses: dict[str, float] = {}
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(self.device)
                att = batch["attention_mask"].to(self.device)
                lab = batch["labels"].to(self.device)
                out = self.model(input_ids=ids, attention_mask=att)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = lab[:, 1:].contiguous()
                mask = shift_labels != -100
                if mask.sum() == 0:
                    for eid in batch["example_ids"]:
                        losses[eid] = 0.0
                    continue
                lp = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                ).view(shift_labels.shape)
                per_ex = (lp * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                for eid, val in zip(batch["example_ids"], per_ex.tolist(), strict=False):
                    losses[str(eid)] = float(val)
        return losses

    def save_checkpoint(self, path: str | Path, final: bool = False) -> None:
        self.ctx.barrier()
        if self.ctx.rank == 0:
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)
            self._unwrap().save_pretrained(p)
            self.tokenizer.save_pretrained(p) if self.tokenizer is not None else None
            (p / "trainer_state.json").write_text(
                json.dumps({"final": final, "cfg": self.cfg.__dict__}, indent=2, default=str),
                encoding="utf-8",
            )
            self.logger.write_json("gpu_history.json", [s.to_dict() for s in self.monitor.history])
        self.ctx.barrier()

    def close(self) -> None:
        self.ctx.cleanup()
