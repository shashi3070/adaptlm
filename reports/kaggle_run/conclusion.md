# AdaptLM run conclusion

- Generated: `2026-12-19T21:26:05.355937+00:00`
- Experiment: `E7_adaptive`
- Mode: `compact_real_kaggle`
- Model: `Qwen/Qwen3-1.7B-Base`

## Environment

- CUDA available: `True`
- PyTorch CUDA: `13.0`
- Visible GPUs: `2`
- GPU names: `Tesla T4, Tesla T4`
- CPU cores: `4`

## Data

- `general_replay`: `200` examples
- `synthetic_train`: `600` examples
- `test_real`: `16` examples
- `validation`: `18` examples
- `verified_train`: `300` examples

## Process status

- Training return code: `0`
- Adaptive return code: `0`
- Final evaluation return code: `0`
- Selected examples: `600`
- Adaptive iterations: `1`
- Replay ratios: `[0.15]`

## Metrics from generated reports

| Metric | Baseline | Final | Delta |
|---|---:|---:|---:|
| `domain.exact_match` | 0.000000 | 0.000000 | 0.000000 |
| `domain.word_accuracy` | 0.246191 | 0.175498 | -0.070693 |
| `domain.semantic` | 0.357544 | 0.460465 | 0.102920 |
| `general.exact_match` | 0.000000 | 0.260000 | 0.260000 |
| `general.semantic` | 0.000000 | 0.260000 | 0.260000 |

- Final real-world metric available: `0.460465`
- GPU samples: `6`
- Peak allocated memory: `3.326` GB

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
