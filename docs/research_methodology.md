# Research methodology

## Hypothesis

A small language model can acquire domain knowledge more efficiently when examples are selected by expected learning value, while a retention controller protects previously learned capabilities and real-world validation feedback guides subsequent training iterations.

This repository implements an explicit, measurable policy to test the hypothesis. It does not assume the hypothesis is true. Conclusions require controlled ablations E0-E7, repeated seeds, and an untouched final test set.

## Formal scoring

For candidate x:

S(x) = w_n N(x) + w_d D(x) + w_v V(x) + w_q Q(x) + w_u U(x)

- N(x) = 1 - max similarity to selected examples.
- D(x) = normalized negative log-likelihood of the target.
- V(x) = category/cluster saturation penalty.
- Q(x) = reliability, schema, consistency and duplicate-aware score.
- U(x) = normalized predictive entropy or disagreement.

Weights are read from YAML and normalized. Defaults are 0.20, 0.20, 0.20, 0.25, 0.15.

## Controller policy

At each iteration the controller selects a batch, trains, evaluates domain and general sets, estimates forgetting, analyzes errors, and logs a decision.

The conceptual objective is:

J = domain_improvement - lambda * general_forgetting - mu * training_cost

The implementation uses an explicit proxy from measured validation deltas, forgetting, and elapsed time. It does not claim direct optimization of the conceptual expression.

## Established methods and proposed integration

Established methods: LoRA/QLoRA, DDP, replay, EWC, knowledge distillation, entropy-based uncertainty, clustering, and active-learning selection.

Framework-level contribution under investigation: a feedback loop that couples information-guided selection, domain/general forgetting measurements, validation error categories, and adaptive replay under a controlled compute budget. Novelty must be assessed against active learning, continual learning, curriculum learning, data Shapley, domain-adaptive pretraining, and synthetic-data validation literature before any paper claim.

## Bias and limitations

- Difficulty and uncertainty are correlated.
- Quality scores may encode source bias.
- General proxy benchmarks are imperfect stand-ins for pretraining capabilities.
- Synthetic-to-real transfer depends on validation set representativeness.
- Final test leakage must be prevented by dataset splits and leakage checks.
