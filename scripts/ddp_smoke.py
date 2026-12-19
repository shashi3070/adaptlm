from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from adaptlm.training.distributed import DistributedContext


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pred = self.net(x)
        if y is None:
            return {"logits": pred}
        return {"logits": pred, "loss": nn.functional.mse_loss(pred, y)}


def main() -> None:
    p = argparse.ArgumentParser(description="CPU/GPU DDP smoke test for AdaptLM")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--out", default="outputs/ddp_smoke")
    p.add_argument("--backend", default="gloo")
    args = p.parse_args()
    ctx = DistributedContext.init(backend=args.backend)
    torch.manual_seed(42)
    x = torch.randn(64, 4)
    y = x[:, :1] * 2.0
    ds = TensorDataset(x, y)
    sampler = DistributedSampler(
        ds, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=42
    )
    loader = DataLoader(ds, batch_size=4, sampler=sampler)
    device = torch.device(
        f"cuda:{ctx.local_rank}" if torch.cuda.is_available() and args.backend == "nccl" else "cpu"
    )
    model = TinyNet().to(device)
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    ddp.train()
    step, last_loss = 0, 0.0
    for epoch in range(10):
        sampler.set_epoch(epoch)
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            out = ddp(bx, by)
            out["loss"].backward()
            opt.step()
            last_loss = float(out["loss"].detach())
            step += 1
            if step >= args.steps:
                break
        if step >= args.steps:
            break
    if ctx.rank == 0:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        payload = {
            "world_size": ctx.world_size,
            "device": str(device),
            "steps": step,
            "final_loss": last_loss,
            "gpu": torch.cuda.is_available(),
        }
        (Path(args.out) / "smoke_result.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(json.dumps(payload, indent=2))
    ctx.barrier()
    ctx.cleanup()


if __name__ == "__main__":
    main()
