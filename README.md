# AdaptLM

AdaptLM is a reproducible research framework for feedback-driven domain adaptation of small language models. The default experiment adapts `Qwen/Qwen3-1.7B-Base` to pharma/healthcare terminology. It uses PyTorch Distributed Data Parallel, LoRA/QLoRA options, information-guided data selection, replay/retention controls, validation-only decisions, and structured reports.

ColexPand (`shashi0001/colexpand-column-expander-2.0b`) is treated only as a reference/comparison point. Experiments start from the original Qwen base model.

## Install

```powershell
python -m pip install -r requirements.txt
```

On Kaggle, select **GPU T4 x2**, set **Internet On**, and add `shashi3070/adaptlm` via **Add Data → GitHub**. The notebook automatically copies that repo into `/kaggle/working/adaptlm`. If the real pharma dataset files are absent, it automatically switches to the committed smoke datasets and tiny model so **Run All** completes end-to-end; set `ADAPTLM_FORCE_SMOKE=1` to force that mode. Add the real dataset files before running if you want Qwen3-1.7B-Base results.

## Layout

- `configs/`: YAML experiment and ablation configs.
- `src/adaptlm/`: data, selection, training, validation, controller, and monitoring packages.
- `scripts/`: executable entrypoints.
- `notebooks/AdaptLM_Kaggle_Dual_GPU.ipynb`: executable dual-GPU Kaggle notebook.
- `docs/`: methodology, experimental design, DDP, selection, continual learning, evaluation, and framework architecture notes.
- `docs/framework_architecture.md`: comprehensive Mermaid diagrams, module map, data/control flow, DDP runtime, experiments, outputs, and verification status.
- `docs/framework_architecture.png`: high-resolution framework architecture image.
- `tests/`: unit and integration tests.
- `reports/`: implementation report and generated artifacts.

## Hardware inspection

```powershell
$env:PYTHONPATH="src"
python scripts/inspect_environment.py --config configs/pharma_qwen.yaml --require-dual-gpu
```

The framework detects visible GPUs, CUDA availability, device names, GPU memory, CPU count, RAM, disk space, and distributed world size. Use `--require-dual-gpu` to fail clearly when fewer than two GPUs are visible.

## Prepare data

```powershell
python scripts/prepare_data.py --config configs/pharma_qwen.yaml --source datasets/pharma/raw.jsonl --out-dir datasets/pharma/prepared --domain pharma
```

Cleaning, normalization, exact/near deduplication, quality filtering, and train/validation/test splitting are deterministic via the configured seed. Final test data must remain isolated from selection, replay, early stopping, and controller feedback.

## Single-node dual-GPU DDP training

On Kaggle Linux with two GPUs:

```bash
PYTHONPATH=src torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --config configs/pharma_qwen.yaml \
  --train-file datasets/pharma/prepared/train.jsonl \
  --eval-file datasets/pharma/prepared/validation.jsonl \
  --output-dir outputs/kaggle_run
```

On Windows PowerShell, DDP launch may fail because some PyTorch builds request libuv. The included two-process `gloo` smoke test uses `torch.multiprocessing.spawn` instead:

```powershell
$env:PYTHONPATH="src"
python scripts/ddp_smoke_spawn.py --world-size 2 --steps 5 --out outputs/ddp_smoke --backend gloo
```

DDP uses one process per GPU, `DistributedSampler`, gradient all-reduce, gradient accumulation, AMP, and rank-0-only checkpoint saving. It does not use `DataParallel` or `device_map="auto"` as a DDP substitute. Effective global batch size is `per_gpu_batch_size * world_size * gradient_accumulation_steps`.

## Full adaptive controller

```bash
PYTHONPATH=src python scripts/run_adaptive.py \
  --config configs/pharma_qwen.yaml \
  --train-file datasets/pharma/prepared/train.jsonl \
  --domain-eval datasets/pharma/prepared/validation.jsonl \
  --general-eval datasets/general_replay/validation.jsonl \
  --real-eval datasets/pharma_test_real.jsonl \
  --general-replay datasets/general_replay/train.jsonl \
  --output-dir outputs/adaptive_run
```

The controller logs selection scores, replay ratios, learning-rate decisions, domain/general/real-world metrics, forgetting, proxy objective values, error analyses, and compute time. Decisions use validation signals only; final test data is reserved for `evaluate.py`.

## Evaluate

```bash
PYTHONPATH=src python scripts/evaluate.py \
  --config configs/pharma_qwen.yaml \
  --model-name outputs/kaggle_run/checkpoints/final \
  --test-file datasets/pharma/prepared/test.jsonl \
  --real-file datasets/pharma_test_real.jsonl \
  --general-file datasets/general_replay/validation.jsonl \
  --output-dir outputs/kaggle_run
```

Evaluation reports domain accuracy, semantic similarity, general-capability retention, per-category error analysis, and forgetting metrics when prior baselines exist.

## Ablations

List E0-E7 experiments:

```powershell
python scripts/run_experiments.py --config configs/experiments/ablations.yaml --output-dir outputs/ablations
```

Execute them after preparing datasets and replacing placeholders in the ablation config. Multi-seed execution should use distinct output directories and seeds.

## Reports

```powershell
$env:PYTHONPATH="src"
python scripts/generate_report.py --output-dir outputs/kaggle_run --experiment E7_adaptive
```

This writes `reports/metrics.csv`, `reports/gpu_history.csv`, and charts from actual evaluation/telemetry files in the chosen output directory.

## Tests and lint

```powershell
python -m pytest
python -m ruff check .
```

Current local status: 13 tests pass and Ruff reports no issues. See `reports/implementation_report.md` for facts about what was actually executed and what remains unverified.

## Research status

No research hypothesis is claimed as confirmed or refuted. Qwen/Qwen3-1.7B-Base was not trained locally, no dual-GPU hardware was available locally, and no GPU-hour usage is claimed. Run the Kaggle notebook and E0-E7 ablations before drawing conclusions.
