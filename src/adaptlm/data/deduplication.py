from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from adaptlm.data.cleaning import normalize_text
from adaptlm.data.schema import Example


@dataclass
class DedupResult:
    kept: list[Example]
    removed: list[Example]


def exact_dedup(examples: list[Example]) -> DedupResult:
    seen: set[str] = set()
    kept: list[Example] = []
    removed: list[Example] = []
    for ex in examples:
        key = normalize_text(ex.input) + "||" + normalize_text(ex.target)
        if key in seen:
            removed.append(ex)
        else:
            seen.add(key)
            kept.append(ex)
    return DedupResult(kept=kept, removed=removed)


def near_dedup(
    examples: list[Example], threshold: float = 0.95, max_features: int = 50000
) -> DedupResult:
    if len(examples) < 2:
        return DedupResult(kept=list(examples), removed=[])
    texts = [normalize_text(ex.input) + " => " + normalize_text(ex.target) for ex in examples]
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2)).fit_transform(texts)

    kept: list[Example] = []
    kept_vecs = None
    removed: list[Example] = []
    for i, ex in enumerate(examples):
        v = vec[i]
        if kept_vecs is None:
            kept.append(ex)
            kept_vecs = v
            continue
        sims = cosine_similarity(v, kept_vecs).ravel()
        if float(sims.max()) >= threshold:
            removed.append(ex)
        else:
            kept.append(ex)

            from scipy.sparse import vstack

            kept_vecs = vstack([kept_vecs, v])
    return DedupResult(kept=kept, removed=removed)
