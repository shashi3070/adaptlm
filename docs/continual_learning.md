# Continual learning

## Replay pools

Supported pools: domain, general, and previous_domain. Initial mixture is 75% pharma, 15% general replay, 10% previous-domain replay. These are starting values, not optima.

## Adaptive controller

`RetentionController` keeps a moving window of domain score, general score, and loss. If smoothed general forgetting exceeds `forgetting_threshold` for `patience` observations, it increases replay and scales down the learning rate. If the domain score plateaus while retention is stable, it recommends stopping.

## Parameter protection

- LoRA is the default PEFT method.
- QLoRA is configurable with compatibility checks.
- EWC is implemented as diagonal Fisher regularization with a parameter cap.
- Knowledge distillation uses a frozen teacher on general replay data.

Each mechanism is independently configurable so ablations can isolate contributions. Do not combine mechanisms without an explicit ablation.

## Memory

EWC stores anchor and Fisher tensors for capped parameters. Full EWC over a 1.7B model is impractical on Kaggle-scale memory; use LoRA parameters or a small capped subset.
