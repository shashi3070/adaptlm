# AdaptLM run conclusion

- Generated: `2026-12-19T20:09:40.103253+00:00`
- Experiment: `local_compact_real`
- Mode: `compact_real_local`
- Model: `Qwen/Qwen3-1.7B-Base`

## Environment

- CUDA available: `True`
- PyTorch CUDA: `12.8`
- Visible GPUs: `1`
- GPU names: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- CPU cores: `16`

## Data

- `general_replay`: `200` examples
- `synthetic_train`: `600` examples
- `test`: `16` examples
- `validation`: `18` examples
- `verified_train`: `300` examples

## Process status

- Training return code: `0`
- Adaptive return code: `0`
- Final evaluation return code: `0`
- Selected examples: `2`
- Adaptive iterations: `1`
- Replay ratios: `[0.15]`

## Metrics from generated reports

| Metric | Baseline | Final | Delta |
|---|---:|---:|---:|
| `domain.exact_match` | 0.000000 | 0.000000 | 0.000000 |
| `domain.word_accuracy` | 0.246191 | 0.093477 | -0.152714 |
| `domain.semantic` | 0.361650 | 0.286646 | -0.075004 |
| `general.exact_match` | 0.000000 | 0.000000 | 0.000000 |
| `general.semantic` | 0.000000 | 0.000000 | 0.000000 |

- Final real-world metric available: `0.286646`
- GPU samples: `2`
- Peak allocated memory: `3.299` GB

## Artifacts

- `accuracy_comparison.png`
- `adaptive_report.json`
- `baseline_evaluation.json`
- `data_manifest.json`
- `final_evaluation.json`
- `gpu_memory.png`
- `hardware.json`
- `metrics.csv`
- `run_metadata.json`
- `run_status.json`

## Limitations

- This is an execution report, not a confirmed research result.
- The compact dataset is a deterministic subset of processed ColexPand data, not the full corpus.
- Final test data was reserved for the final evaluation step.
