# Data selection

## Components

`NoveltyScorer` uses TF-IDF or sentence-transformer embeddings and compares candidates to selected examples without forming a full candidate x candidate matrix for all data.

`DifficultyScorer` normalizes target negative log-likelihood. High-loss examples with poor quality are risky; quality filtering is mandatory before accepting them.

`DiversityScorer` combines category saturation with TF-IDF KMeans cluster saturation.

`QualityScorer` combines source reliability, declared quality, schema consistency, and conflict handling.

`UncertaintyScorer` supports entropy from token log-probabilities and disagreement across samples/predictions. Cost: entropy is one forward pass per example; disagreement is k forward passes or k sampled continuations.

## Strategies

- random
- quality_only
- difficulty_only
- novelty_only
- diversity_only
- information_guided

Every selection saves example IDs and per-component scores in the output reports directory.

## Normalization

All scores are clipped to [0,1]. Difficulty is min-max normalized within the candidate batch; novelty is similarity complement; diversity and quality are already bounded; uncertainty is normalized entropy or disagreement fraction.
