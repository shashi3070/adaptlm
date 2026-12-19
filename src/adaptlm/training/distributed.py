from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adaptlm.utils.common import setup_logging


def _run(cmd: list[str]) -> str:
    try:
        return (
            subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False).stdout
            or ""
        )
    except Exception:
        return ""


def detect_hardware() -> dict[str, Any]:
    report: dict[str, Any] = {
        "cuda_available": False,
        "torch_cuda_version": None,
        "gpu_count": 0,
        "gpus": [],
        "cpu_count": os.cpu_count() or 0,
        "ram_gb": None,
        "disk_free_gb": None,
    }
    try:
        import psutil

        report["ram_gb"] = round(psutil.virtual_memory().available / (1024**3), 2)
        report["disk_free_gb"] = round(psutil.disk_usage(str(Path.cwd())).free / (1024**3), 2)
    except Exception:
        pass
    try:
        import torch

        report["cuda_available"] = bool(torch.cuda.is_available())
        if hasattr(torch.version, "cuda"):
            report["torch_cuda_version"] = torch.version.cuda
        count = torch.cuda.device_count() if report["cuda_available"] else 0
        report["gpu_count"] = count
        utilization = _nvidia_smi_utilization()
        for i in range(count):
            name = torch.cuda.get_device_name(i)
            total, _ = torch.cuda.get_device_properties(i).total_memory, None
            report["gpus"].append(
                {
                    "index": i,
                    "name": name,
                    "memory_total_gb": round(total / (1024**3), 2),
                    "utilization_percent": utilization.get(i),
                    "available": True,
                }
            )
    except Exception as e:
        report["torch_error"] = str(e)
    return report


def _nvidia_smi_utilization() -> dict[int, int]:
    out = _run(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"])
    result: dict[int, int] = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            result[int(parts[0])] = int(parts[1])
    return result


def print_hardware_report(report: dict[str, Any] | None = None) -> dict[str, Any]:
    report = report or detect_hardware()
    print("=" * 64)
    print("AdaptLM hardware report")
    print("=" * 64)
    print(
        f"CUDA available: {report['cuda_available']}; PyTorch CUDA: {report['torch_cuda_version']}"
    )
    print(f"Visible GPUs: {report['gpu_count']}; CPU cores: {report['cpu_count']}")
    print(f"RAM available: {report['ram_gb']} GB; disk free: {report['disk_free_gb']} GB")
    for gpu in report["gpus"]:
        print(
            f"GPU {gpu['index']}: {gpu['name']} | {gpu['memory_total_gb']} GB | "
            f"util={gpu.get('utilization_percent')}% | available={gpu['available']}"
        )
    print(f"Distributed world size: {max(report['gpu_count'], 1)}")
    print(
        f"Training mode: {'Distributed Data Parallel' if report['gpu_count'] > 1 else 'Single GPU/CPU'}"
    )
    print("=" * 64)
    return report


@dataclass
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    backend: str
    initialized: bool

    @classmethod
    def init(cls, backend: str = "nccl", require_distributed: bool = False) -> "DistributedContext":
        rank = int(os.environ.get("RANK", 0))
        world = int(os.environ.get("WORLD_SIZE", 1))
        local = int(os.environ.get("LOCAL_RANK", rank))
        if world <= 1:
            if require_distributed:
                raise RuntimeError(
                    "Dual-GPU distributed mode was requested, but WORLD_SIZE<=1. Launch via torchrun --nproc_per_node=2."
                )
            return cls(rank=0, world_size=1, local_rank=0, backend=backend, initialized=False)
        try:
            import torch
            import torch.distributed as dist

            if backend == "nccl" and not torch.cuda.is_available():
                raise RuntimeError(
                    "NCCL requested but CUDA is unavailable; use --distributed.backend gloo for CPU tests."
                )
            if not dist.is_initialized():
                dist.init_process_group(backend=backend, rank=rank, world_size=world)
            if torch.cuda.is_available():
                torch.cuda.set_device(local)
            return cls(
                rank=rank, world_size=world, local_rank=local, backend=backend, initialized=True
            )
        except Exception as e:
            raise RuntimeError(
                f"Distributed initialization failed (rank={rank}, world={world}, backend={backend}): {e}"
            ) from e

    def barrier(self) -> None:
        if self.initialized:
            import torch.distributed as dist

            dist.barrier()

    def cleanup(self) -> None:
        if self.initialized:
            import torch.distributed as dist

            dist.destroy_process_group()

    def log(self, message: str, debug_all: bool = False) -> None:
        if self.rank == 0 or debug_all:
            setup_logging(rank=self.rank).info(message)


def launch_torchrun(
    script: str,
    nproc_per_node: int,
    args: list[str],
    python_executable: str | None = None,
) -> int:
    cmd = [
        sys.executable if python_executable is None else python_executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(nproc_per_node),
        script,
        *args,
    ]
    print("Launching:", " ".join(cmd))
    env = os.environ.copy()
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)
