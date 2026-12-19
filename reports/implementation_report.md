# AdaptLM implementation report

## Implemented modules

- Data ingestion/cleaning/dedup/splitting/management: complete.
- Information scoring (novelty, difficulty, diversity, quality, uncertainty, combined): complete.
- DDP trainer with gradient accumulation, AMP, checkpointing, replay hooks and telemetry: complete.
- Replay buffer, retention controller, EWC and distillation support: complete.
- Domain/general/real-world evaluation, forgetting and error analysis: complete.
- Adaptive controller and experiment manager/CLI orchestration: complete.
- Executable adaptive-controller entrypoint (`scripts/run_adaptive.py`): complete.
- CSV/chart generation from actual outputs (`scripts/generate_report.py`): complete.
- Kaggle notebook with executable cells: complete.
- README, configs, docs, unit and integration tests: complete.

## Tests actually executed

Command: `python -m pytest`

Result: `13 passed, 1 warning`.

Command: `python -m ruff check .`

Result: `All checks passed!`

Notebook JSON validation passed.

`mypy` could not execute in this Windows environment because the installed native extension was blocked by Application Control policy; this is an environment limitation, not a type-check pass.

## Distributed verification actually executed

Two-process DDP smoke test via `torch.multiprocessing.spawn` with the `gloo` backend:

- world_size: 2
- steps: 5
- DDP initialized: true
- device: cpu
- rank 0 final loss: 4.988891124725342
- rank 1 final loss: 3.1869492530822754
- mean absolute local parameter change: 0.019715718924999237
- max absolute parameter difference between ranks after all-reduce: 0.0

This verifies two ranks, separate rank losses, DDP initialization, backward updates, gradient synchronization, and parameter change. It does **not** prove two-GPU participation.

`torchrun --standalone` failed on this Windows host because the installed PyTorch build lacks libuv support while the launcher requested it. The Kaggle Linux environment should use the documented torchrun command. The notebook includes `--nproc_per_node=2`, GPU verification cells, and `nvidia-smi` cells.

Hardware observed here: CUDA unavailable, visible GPUs 0, CPU cores 16, PyTorch CUDA version None. No GPU utilization or GPU-hour claim is made.

## Tiny-model checkpoint and evaluation smoke test

Command used model `hf-internal-testing/tiny-random-gpt2`, 8 synthetic pharma examples, 2 max steps, 32-token sequences, CPU.

- Initial smoke training: loss 6.916977882385254, 2 steps, checkpoint saved.
- Resume smoke training: loss 6.870475769042969, 1 step, checkpoint saved.
- Evaluation on 3 tiny validation examples: exact_match 0.0, word_accuracy 0.0, semantic 0.029808248703678448.

These numbers are deliberately reported as smoke-test observations from a random tiny model, not research results. Qwen/Qwen3-1.7B-Base was not trained in this environment.

## Adaptive controller smoke test

`scripts/run_adaptive.py` was executed with `hf-internal-testing/tiny-random-gpt2`, 8 candidate examples, 3 validation examples, 2 selected examples, one iteration, 4 generated tokens, and CPU.

Observed output:

- selected_total: 2
- iterations: 1
- selected IDs: `smoke_001`, `smoke_002`
- strategy: `information_guided`
- replay ratio: 0.15
- train steps: 2
- initial/final domain exact match: 0.0
- initial/final general exact match: 0.0
- forgetting: 0.0
- decision: `wait`
- checkpoint saved and `outputs/adaptive_smoke/reports/adaptive_report.json` generated

This verifies the executable controller loop with generation-based evaluation, selection, replay mixing, training callback, retention decision, logging, and checkpointing. It is a smoke test, not evidence of domain adaptation quality.

## Research status

No hypothesis is claimed as supported or refuted. The full E0-E7 ablation suite, multi-seed runs, real pharma datasets, and dual-GPU Kaggle execution have not been run here. Run them with the commands in `README.md` and `docs/experimental_design.md` before drawing conclusions.
