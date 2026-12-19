# AdaptLM Framework Architecture

AdaptLM is a modular research framework for measuring whether feedback-driven data selection and retention controls improve domain adaptation of a small language model. The default domain is pharma/healthcare terminology and the default starting model is `Qwen/Qwen3-1.7B-Base`.

![AdaptLM framework architecture](framework_architecture.png)

## 1. Purpose and design principles

The framework is built around five principles:

1. **Base-model starting point** — every experiment starts from the original base model; ColexPand is a reference/comparison model, not the default initialization.
2. **Measured feedback** — the controller uses domain metrics, general-capability retention, forgetting, error categories, and compute cost.
3. **Leakage control** — final test data is never used for selection, replay decisions, early stopping, or controller feedback.
4. **Explicit parallelism** — PyTorch DDP uses one process per GPU, `DistributedSampler`, gradient all-reduce, and rank-0-only checkpoint saving.
5. **Reproducibility** — YAML configuration, fixed seeds, recorded selected IDs/scores, structured logs, checkpoints, and machine-readable reports.

## 2. High-level architecture

```mermaid
flowchart LR
    U["Researcher / Kaggle notebook"] --> C["YAML config<br/>configs/*.yaml"]
    C --> HW["Hardware inspection<br/>scripts/inspect_environment.py"]
    C --> DP["Data preparation<br/>scripts/prepare_data.py"]
    DP --> DS["Datasets<br/>train / validation / test / replay"]

    DS --> SEL["Information scorer<br/>novelty, difficulty, diversity,<br/>quality, uncertainty"]
    DS --> CTRL["Adaptive controller<br/>selection + replay + retention"]
    SEL --> CTRL

    C --> TR["DDP trainer<br/>scripts/train.py"]
    CTRL --> TR
    HW --> TR
    TR --> VAL["Validation and evaluation<br/>domain / general / real-world"]
    VAL --> CTRL

    TR --> CKPT["Checkpoints + GPU telemetry"]
    VAL --> REP["Reports + logs + metrics"]
    REP --> AN["Analysis and ablation decisions"]
    AN --> C
```

The central loop is the feedback path from validation back to the controller. The final test set sits outside this loop and is used only by `scripts/evaluate.py` after the adaptive procedure stops.

## 3. Repository map

| Area | Files | Responsibility |
|---|---|---|
| Configuration | `configs/pharma_qwen.yaml`, `configs/general_qwen.yaml`, `configs/experiments/ablations.yaml` | Model, data, training, selection, replay, distributed, controller and E0-E7 experiment settings. |
| Data | `src/adaptlm/data/schema.py`, `ingestion.py`, `cleaning.py`, `deduplication.py`, `splitting.py`, `dataset_manager.py` | JSONL ingestion, normalization, exact/near deduplication, quality scoring, deterministic splits, dataset assembly. |
| Selection | `src/adaptlm/selection/*.py` | Novelty, difficulty, diversity, quality, uncertainty scoring and weighted combination. |
| Training | `src/adaptlm/training/distributed.py`, `trainer.py`, `replay_buffer.py`, `retention_controller.py`, `ewc.py`, `distillation.py` | Hardware detection, DDP context, LoRA/QLoRA training, AMP, gradient accumulation, replay, retention decisions, optional retention primitives. |
| Controller | `src/adaptlm/controller/adaptive_controller.py`, `experiment_manager.py` | Iteration loop, validation feedback, proxy objective, stopping decisions, logs. |
| Validation | `src/adaptlm/validation/*.py` | Domain/general/real-world evaluation, forgetting, error analysis. |
| Monitoring | `src/adaptlm/monitoring/*.py` | Rank-aware structured logging and GPU health telemetry. |
| Utilities | `src/adaptlm/utils/common.py`, `config.py` | Paths, YAML/JSON/JSONL helpers, seeds, config dataclasses and validation. |
| Entrypoints | `scripts/*.py` | Hardware inspection, data preparation, training, adaptive loop, evaluation, ablation execution, report generation, DDP smoke tests. |
| Kaggle | `notebooks/AdaptLM_Kaggle_Dual_GPU.ipynb` | Executable dual-GPU workflow from environment checks through export. |
| Tests | `tests/*.py` | Unit and integration coverage for config, data, selection, validation, DDP and controller behavior. |

## 4. Data pipeline

```mermaid
flowchart LR
    RAW["Raw JSONL<br/>input + target + metadata"] --> LOAD["load_examples<br/>Example dataclass"]
    LOAD --> CLEAN["clean_text<br/>normalization"]
    CLEAN --> DEDUP["exact + near dedup"]
    DEDUP --> QUALITY["quality_score<br/>source, schema, conflicts"]
    QUALITY --> SPLIT["deterministic split<br/>train / validation / test"]
    SPLIT --> TRAINPOOL["Domain candidate pool"]
    SPLIT --> VALPOOL["Development validation"]
    SPLIT --> TESTPOOL["Final test — sealed"]
    AUX["General replay +<br/>previous-domain replay"] --> REPLAY["Separate replay pools"]

    TRAINPOOL --> SCORER["InformationScorer"]
    VALPOOL --> CTRL["Controller feedback"]
    TESTPOOL --> FINAL["Final evaluation only"]
    REPLAY --> CTRL
```

### Example schema

`input` and `target` are required. Optional fields are `domain`, `category`, `source`, `quality`, `example_id`, and arbitrary `metadata` keys.

### Leakage boundary

- Deduplication and conflict checks happen before splitting.
- Validation drives selection adjustments, replay ratios, stopping, and error analysis.
- Final test data is accessed only by `scripts/evaluate.py` after the loop.
- Selected example IDs and scores are written to reports for auditability.

## 5. Information-guided selection

For candidate example `x`:

```text
S(x) = w_n N(x) + w_d D(x) + w_v V(x) + w_q Q(x) + w_u U(x)
```

| Component | Implementation | Signal |
|---|---|---|
| Novelty `N` | `novelty.py` | TF-IDF or sentence-transformer embedding; `1 - max similarity` to selected examples. |
| Difficulty `D` | `difficulty.py` | Normalized target negative log-likelihood or supplied loss values. |
| Diversity `V` | `diversity.py` | Category saturation plus KMeans cluster saturation. |
| Quality `Q` | `quality.py` | Source reliability, declared quality, schema consistency, conflict/duplicate handling. |
| Uncertainty `U` | `uncertainty.py` | Entropy from token log-probabilities or disagreement across sampled predictions. |

Default normalized weights are novelty `0.20`, difficulty `0.20`, diversity `0.20`, quality `0.25`, uncertainty `0.15`. Supported strategies are `random`, `quality_only`, `difficulty_only`, `novelty_only`, `diversity_only`, and `information_guided`.

```mermaid
flowchart TB
    CAND["Candidate examples"] --> N["Novelty score"]
    CAND --> D["Difficulty score"]
    CAND --> V["Diversity score"]
    CAND --> Q["Quality score"]
    CAND --> U["Uncertainty score"]
    N --> W["Weighted combination"]
    D --> W
    V --> W
    Q --> W
    U --> W
    W --> RANK["Rank candidates"]
    RANK --> SELECT["Select top-k IDs"]
    SELECT --> LOG["Save selected IDs + scores"]
```

## 6. Adaptive controller loop

```mermaid
sequenceDiagram
    participant C as AdaptiveController
    participant S as InformationScorer
    participant R as ReplayBuffer
    participant T as Trainer callback
    participant V as Validation evaluators
    participant L as ExperimentLogger

    C->>V: Initial domain + general evaluation
    V-->>C: Baseline metrics
    loop Each iteration
        C->>S: Score available candidates
        S-->>C: Component + combined scores
        C->>C: Select next batch
        C->>R: Sample domain/general/previous-domain mix
        R-->>C: Training batch
        C->>T: Train on mixed batch
        T-->>C: loss, steps, seconds
        C->>V: Domain, general, optional real-world evaluation
        V-->>C: Metrics + error analysis
        C->>C: Compute forgetting and proxy objective
        C->>C: Retention decision
        C->>L: Log decision, scores, metrics, errors
        C->>C: Stop if configured condition is met
    end
    C->>L: Write experiment_report.json
```

The proxy objective recorded in logs is:

```text
J_proxy = domain_improvement
          - lambda_forgetting * absolute_forgetting
          - mu_cost * seconds_per_example
```

This is an explicit measurable proxy, not a claim of directly optimizing the conceptual objective in continuous form.

### Retention decision

`RetentionController` observes smoothed domain score, general score, baseline general score, and training loss. It can recommend `wait`, increase replay, reduce replay, or stop after a plateau/forgetting pattern. Current replay ratios start at domain `75%`, general replay `15%`, previous-domain replay `10%`.

## 7. DDP training runtime

```mermaid
flowchart TB
    LR["torchrun<br/>--nproc_per_node=2"] --> R0["Rank 0<br/>GPU 0"]
    LR --> R1["Rank 1<br/>GPU 1"]
    R0 --> CTX["DistributedContext.init<br/>NCCL backend"]
    R1 --> CTX
    CTX --> DS["DistributedSampler<br/>disjoint data shards"]
    DS --> M0["Model replica + LoRA<br/>rank 0"]
    DS --> M1["Model replica + LoRA<br/>rank 1"]
    M0 --> BP["Forward + backward"]
    M1 --> BP
    BP --> AR["Gradient all-reduce"]
    AR --> OPT["Optimizer step on each rank"]
    OPT --> MON["GPU telemetry"]
    OPT --> SAVE["Rank-0-only checkpoint"]
```

Effective global batch size:

```text
per_gpu_batch_size * world_size * gradient_accumulation_steps
```

### Training features

- LoRA is the default PEFT method; QLoRA is attempted when configured and falls back to non-quantized LoRA if initialization fails.
- AMP uses BF16 or FP16 on CUDA, disabled on CPU.
- Gradient clipping and gradient accumulation are applied before optimizer steps.
- `DistributedSampler.set_epoch` is called for every epoch.
- Checkpoint saving uses a barrier, rank-0-only `save_pretrained`, tokenizer save, `trainer_state.json`, and GPU history.
- GPU health logs include rank, device, allocated/reserved memory, global batch size, steps/second, and throughput.

## 8. Evaluation and reporting

```mermaid
flowchart LR
    MODEL["Checkpoint"] --> P["Generate predictions"]
    EVAL["Validation sets"] --> P
    P --> DOM["Domain evaluator<br/>exact / word / semantic / category"]
    P --> GEN["General evaluator"]
    P --> REAL["Real-world evaluator<br/>unseen abbreviation / OOD / schema"]
    DOM --> FORG["Forgetting metrics"]
    GEN --> FORG
    DOM --> ERR["Error analyzer"]
    REAL --> ERR
    FORG --> REP["final_evaluation.json"]
    ERR --> REP
    DOM --> CSV["metrics.csv + charts"]
    FORG --> CSV
```

Domain metrics include normalized exact match, word-level accuracy, semantic similarity with exact-match fallback, per-category accuracy, and real-world subsets. Forgetting is `general_score_before - general_score_after`; relative forgetting divides by the baseline.

## 9. Experiment matrix

| Experiment | Purpose | Primary control |
|---|---|---|
| E0 | Original `Qwen3-1.7B-Base` baseline | No adaptation. |
| E1 | Random sampling + LoRA | Random candidate selection. |
| E2 | Quality-filtered sampling + LoRA | `quality_only` strategy. |
| E3 | Information-guided selection + LoRA | Default weighted score. |
| E4 | E3 + fixed replay | `adaptive: false`. |
| E5 | E3 + adaptive replay | `adaptive: true`. |
| E6 | Synthetic-to-real feedback | Real-world validation feedback. |
| E7 | Full adaptive framework | Selection, adaptive replay and optional retention mechanisms. |

```mermaid
flowchart LR
    E0["E0 base"] --> E1["E1 random + LoRA"]
    E1 --> E2["E2 quality + LoRA"]
    E2 --> E3["E3 information + LoRA"]
    E3 --> E4["E4 fixed replay"]
    E4 --> E5["E5 adaptive replay"]
    E5 --> E6["E6 synthetic-to-real feedback"]
    E6 --> E7["E7 full adaptive"]
```

All experiments should share tokenizer, prompt format, splits, effective token budget, precision policy, LoRA configuration, sequence length, and seed policy. Report mean and standard deviation over multiple seeds when feasible.

## 10. Entrypoints

| Script | Purpose | Typical command |
|---|---|---|
| `inspect_environment.py` | GPU/CPU/RAM/disk and CUDA report | `python scripts/inspect_environment.py --config configs/pharma_qwen.yaml --require-dual-gpu` |
| `prepare_data.py` | Clean, deduplicate, score and split raw JSONL | `python scripts/prepare_data.py --config configs/pharma_qwen.yaml --source raw.jsonl --out-dir datasets/pharma/prepared` |
| `train.py` | DDP training entrypoint | `torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/pharma_qwen.yaml --train-file train.jsonl` |
| `run_adaptive.py` | Full selection/replay/controller loop | `python scripts/run_adaptive.py --config configs/pharma_qwen.yaml --train-file train.jsonl --domain-eval validation.jsonl` |
| `evaluate.py` | Final domain/general/real evaluation | `python scripts/evaluate.py --config configs/pharma_qwen.yaml --model-name checkpoint --test-file test.jsonl` |
| `run_experiments.py` | Plan or execute E0-E7 | `python scripts/run_experiments.py --config configs/experiments/ablations.yaml --output-dir outputs/ablations` |
| `generate_report.py` | CSV and chart artifacts from actual output JSON | `python scripts/generate_report.py --output-dir outputs/kaggle_run --experiment E7_adaptive` |
| `ddp_smoke_spawn.py` | Two-process CPU DDP synchronization test | `python scripts/ddp_smoke_spawn.py --world-size 2 --steps 5 --out outputs/ddp_smoke --backend gloo` |

## 11. Kaggle execution path

```mermaid
flowchart TB
    INSTALL["Install requirements"] --> VERIFY["Enable GPU T4 x2<br/>run nvidia-smi"]
    VERIFY --> DATA["Add GitHub repo + datasets"]
    DATA --> BASE["Baseline evaluation"]
    BASE --> SCORE["Information-guided selection"]
    SCORE --> TRAIN["torchrun nproc_per_node=2"]
    TRAIN --> ADAPT["Adaptive controller / replay"]
    ADAPT --> FINAL["Synthetic-to-real final evaluation"]
    FINAL --> REPORT["CSV + charts + archive"]
```

The notebook sets `PYTHONPATH` to the project `src` directory, derives `NPROC` from detected GPU count, uses no hard-coded Kaggle paths, and archives results under `OUTPUT_DIR`.

## 12. Output artifacts

| Path | Contents |
|---|---|
| `checkpoints/final/` | Model/PEFT weights, tokenizer, trainer state. |
| `logs/events.jsonl` | Structured iteration, evaluation, decision and error-analysis records. |
| `logs/gpu_history.json` | Per-step GPU telemetry. |
| `logs/selection_scores_iter_*.json` | Per-example component and combined scores. |
| `reports/selected_iter_*.jsonl` | Selected examples for each iteration. |
| `reports/final_evaluation.json` | Final domain, general and real-world metrics. |
| `reports/adaptive_report.json` | Initial/final metrics, iteration records, selected count and timing. |
| `reports/metrics.csv` | Flattened metrics exported by `generate_report.py`. |
| `reports/gpu_history.csv` | GPU telemetry exported as CSV. |
| `reports/accuracy_comparison.png`, `reports/gpu_memory.png` | Generated charts. |

## 13. Verification status

Actually executed locally:

- `python -m pytest`: **13 passed, 1 warning**.
- `python -m ruff check .`: **All checks passed!**
- Notebook JSON validation: passed.
- Two-process CPU DDP smoke test: DDP initialized, separate rank losses, parameter change, and `param_sync_max_abs_diff = 0.0`.
- Tiny-model train, resume, evaluation and adaptive-controller smoke runs: passed.
- E0-E7 planning: all eight experiments generated successfully.
- Report generation: metrics CSV and charts written from actual smoke output.

Not executed here:

- Real dual-GPU training.
- Qwen3-1.7B-Base adaptation.
- Full E0-E7 benchmark suite or multi-seed study.
- Real pharma dataset results.

No research hypothesis is claimed as confirmed or refuted. See `reports/implementation_report.md` for exact observed numbers and environment limitations.

## 14. Implementation boundaries and extension points

Current wiring:

- `run_adaptive.py` wires the full controller loop to generation-based evaluation, selection, replay, training, logging and checkpointing.
- `train.py` wires DDP training and checkpointing; it does not itself run the feedback controller.
- `run_experiments.py` plans and executes the configured train/evaluate matrix; E4-E7 semantics still depend on having the corresponding datasets and controller behavior available in the executed entrypoint.
- `ewc.py` and `distillation.py` provide standalone primitives; they are not automatically applied inside `DDPTrainer.train_epoch`.
- Retention decisions are logged, including a learning-rate scale value; the current controller does not mutate optimizer learning rates between iterations.

Natural extension points:

1. Wire EWC/distillation into the trainer callback for E7.
2. Broadcast controller decisions from rank 0 in multi-GPU adaptive runs.
3. Apply retention learning-rate scaling to optimizer parameter groups.
4. Add paired bootstrap confidence intervals and multi-seed aggregate tables.
5. Add dataset cards, license tracking, and leakage assertions for real pharma datasets.
6. Replace proxy-cost timing with token-count-normalized compute accounting.
