# AdaptLM

AdaptLM is a reproducible research framework for feedback-driven domain adaptation of small language models. The default experiment adapts `Qwen/Qwen3-1.7B-Base` to pharma/healthcare terminology. It uses PyTorch Distributed Data Parallel, LoRA/QLoRA options, information-guided data selection, replay/retention controls, validation-only decisions, and structured reports.

ColexPand (`shashi0001/colexpand-column-expander-2.0b`) is treated only as a reference/comparison point. Experiments start from the original Qwen base model.

## Install

```powershell
python -m pip install -r requirements.txt
```

On Kaggle, select **GPU T4 x2**, set **Internet On**, and add `shashi3070/adaptlm` via **Add Data → GitHub**. The notebook copies that input into `/kaggle/working/adaptlm`, then clones GitHub `main` and refreshes `configs`, `datasets/pharma_real`, `scripts`, `src`, and dependency files because Kaggle GitHub input snapshots can be stale. **Run All** therefore uses `Qwen/Qwen3-1.7B-Base` with real data by default and prints the refreshed commit hash. The dependency cell uninstalls Kaggle's preinstalled `torchao 0.10.0` because newer PEFT versions reject it, and requirements pin PEFT below 0.19. Set `ADAPTLM_FORCE_SMOKE=1` only for a deliberate tiny-model smoke run; missing real data otherwise raises an error instead of silently switching. Hub kernels are disabled to avoid a missing `triton` dependency in newer Transformers builds.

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

`scripts/generate_conclusion.py` reads the generated baseline/final evaluation, adaptive report, hardware, status, and data manifest files and writes `summary.json` plus `conclusion.md` into both the output reports folder and a tracked summary folder. Statements are limited to metrics and statuses found in those artifacts.

## Local compact-real suite

```powershell
$env:PYTHONPATH="src"
python scripts/run_local_suite.py --config configs/local_6gb.yaml --output-dir outputs/local_suite --summary-dir reports/local_suite
```

This suite runs baseline evaluation, short LoRA training, one adaptive iteration, final evaluation on the reserved test split, reporting, and conclusion generation on the compact real dataset. On this host it used one RTX 3050 6GB GPU, PyTorch CUDA 12.8, 600 synthetic, 300 verified, 18 validation, 16 test, and 200 general replay examples. Peak allocated GPU memory was 3.299 GB. The generated conclusion is `reports/local_suite/conclusion.md`.

## Saving Kaggle outputs to GitHub

Kaggle does not push outputs automatically. After **Run All**, download `outputs/kaggle_run/adaptlm_results.zip` from the Kaggle Output panel, extract the `reports/` folder locally into `reports/kaggle_run/`, then commit and push. The notebook also writes `conclusion.md` and `summary.json` to `/kaggle/working/adaptlm/reports/kaggle_run` for this purpose. Direct pushes from the notebook require a GitHub token stored as a Kaggle secret and are not enabled here.

## Tests and lint

```powershell
python -m pytest
python -m ruff check .
```

Current local status: 15 tests pass and Ruff reports no issues. See `reports/implementation_report.md` for facts about what was actually executed and what remains unverified.

## Research status

No research hypothesis is claimed as confirmed or refuted. Qwen/Qwen3-1.7B-Base was trained locally on the compact real dataset for two optimizer steps and one adaptive iteration with one RTX 3050 6GB GPU; this verifies execution only, not adaptation quality. Dual-GPU Kaggle execution, the full E0-E7 ablation suite, multi-seed runs, and GPU-hour measurements are not claimed here. Run those before drawing research conclusions.
