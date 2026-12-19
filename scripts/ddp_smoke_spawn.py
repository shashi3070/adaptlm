from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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


def worker(
    rank: int, world_size: int, init_file: Path, steps: int, out_dir: Path, backend: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29511"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    ctx = DistributedContext.init(backend=backend)
    if ctx.rank != rank or ctx.world_size != world_size:
        raise RuntimeError(
            f"rank mismatch: expected {rank}/{world_size}, got {ctx.rank}/{ctx.world_size}"
        )
    torch.manual_seed(42)
    x = torch.randn(64, 4)
    y = x[:, :1] * 2.0
    ds = TensorDataset(x, y)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(ds, batch_size=4, sampler=sampler)
    device = torch.device("cpu")
    model = TinyNet().to(device)
    initial_param = model.net[0].weight.detach().clone()
    ddp = DDP(model, device_ids=None)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    ddp.train()
    step, last_loss = 0, 0.0
    for epoch in range(10):
        sampler.set_epoch(epoch)
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            out = ddp(bx, by)
            out["loss"].backward()
            opt.step()
            last_loss = float(out["loss"].detach())
            step += 1
            if step >= steps:
                break
        if step >= steps:
            break
    changed = float((ddp.module.net[0].weight.detach() - initial_param).abs().mean())
    gathered_losses = [torch.zeros(1) for _ in range(world_size)]
    dist.all_gather(gathered_losses, torch.tensor([last_loss]))
    local_param = ddp.module.net[0].weight.detach().reshape(-1)
    gathered_params = [torch.zeros_like(local_param) for _ in range(world_size)]
    dist.all_gather(gathered_params, local_param)
    param_sync_max_abs_diff = max(
        float((gathered_params[0] - p).abs().max()) for p in gathered_params[1:]
    )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "world_size": world_size,
            "steps": step,
            "rank_losses": [float(t.item()) for t in gathered_losses],
            "local_param_mean_abs_change": changed,
            "param_sync_max_abs_diff": param_sync_max_abs_diff,
            "device": str(device),
            "ddp_initialized": ctx.initialized,
        }
        (out_dir / "smoke_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
    ctx.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="DDP smoke test via torch.multiprocessing.spawn")
    p.add_argument("--world-size", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--out", default="outputs/ddp_smoke")
    p.add_argument("--backend", default="gloo")
    args = p.parse_args()
    init_file = Path(args.out) / "init"
    init_file.parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        worker,
        args=(args.world_size, init_file, args.steps, Path(args.out), args.backend),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
