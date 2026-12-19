# Evaluation

## Domain metrics

- Exact match after normalization.
- Word-level accuracy using token overlap.
- Semantic similarity via sentence embeddings, with exact-match fallback.
- Per-category accuracy.
- Real-world subsets: unseen abbreviations, unseen combinations, OOD, real schemas.

## Retention metrics

Forgetting = general_score_before - general_score_after. Relative forgetting divides by the baseline score. Report absolute and relative values.

## Error categories

Incorrect expansion, incomplete expansion, ambiguous abbreviation, hallucinated expansion, unknown abbreviation, domain confusion, and incorrect hint interpretation.

## Efficiency metrics

Selected examples, training tokens, training time, GPU hours, peak GPU memory, throughput, steps per second, and inference latency.

## Leakage safeguards

- Dedup and conflict detection before splitting.
- Leakage check between train and test splits.
- Final test used only after the adaptive loop stops.
- Development validation drives controller decisions.

## Reporting

Results are written to `reports/final_evaluation.json`, `logs/events.jsonl`, GPU history JSON, selection score JSON, and selected example JSONL files.
