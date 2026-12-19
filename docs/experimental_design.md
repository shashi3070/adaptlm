# Experimental design

## Controlled experiments

| Experiment | Purpose |
|---|---|
| E0 | Original Qwen3-1.7B-Base baseline |
| E1 | Random sampling + LoRA |
| E2 | Quality-filtered sampling + LoRA |
| E3 | Information-guided selection + LoRA |
| E4 | E3 + fixed replay |
| E5 | E3 + adaptive replay |
| E6 | E5 + synthetic-to-real feedback |
| E7 | Full adaptive framework with selected retention mechanisms |

All experiments must share tokenizer, prompt format, data splits, evaluation definitions, effective token budget, precision policy, and seed policy.

## Controls

- Never train on validation or final test data.
- Use the development validation set for adaptive decisions only.
- Keep final test hidden until final evaluation.
- Record selected IDs and scores for every iteration.
- Report mean and standard deviation over multiple seeds when feasible.
- Record GPU hours, peak memory, throughput, and steps per second.

## Fairness

Compare equal training-token budgets, not only equal example counts. When comparing selection strategies, keep model initialization, LoRA rank, optimizer schedule, sequence length, and gradient accumulation fixed.

## Result tables

Do not fill result tables until experiments have actually run. The only executed results committed with this repository are smoke tests; see `reports/implementation_report.md`.
