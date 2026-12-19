# Distributed training

AdaptLM uses PyTorch DistributedDataParallel (DDP). Each process owns one full model replica on one GPU. `DistributedSampler` assigns a different subset to each rank, gradients are all-reduced, and only rank 0 saves shared checkpoints.

Effective global batch size:

effective_global_batch_size = per_gpu_batch_size * world_size * gradient_accumulation_steps

## Launch

Kaggle with two GPUs:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train.py --config configs/pharma_qwen.yaml --train-file datasets/pharma/train.jsonl
```

Use `--nproc_per_node=1` for a single GPU. Do not set `require_dual_gpu: true` unless two GPUs are required; in that case initialization fails clearly instead of silently falling back.

## Hardware report

`scripts/inspect_environment.py` prints CUDA availability, CUDA version, GPU names, memory, GPU count, RAM, disk, and worker mode. The notebook includes `nvidia-smi` cells.

## Health checks

Training logs: rank, local GPU, world size, allocated memory, reserved memory, batch size per GPU, effective global batch size, steps/second, and throughput. `gpu_history.json` stores these records.

## Backend notes

- Use `nccl` on CUDA hosts.
- Use `gloo` for CPU smoke tests.
- If distributed initialization fails, the error explains rank, world size, and backend.
- On some Windows builds, torchrun TCPStore requires `USE_LIBUV=0`. The CPU smoke test in this repository uses `torch.multiprocessing.spawn` to avoid that launcher issue; Kaggle Linux should use torchrun.

## QLoRA

BitsAndBytes quantization may not work in every two-GPU DDP environment. The trainer attempts quantized LoRA only when configured, records failures, and falls back to non-quantized FP16/BF16 LoRA rather than leaving a GPU idle.
