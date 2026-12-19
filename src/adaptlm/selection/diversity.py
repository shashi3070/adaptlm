from __future__ import annotations

from collections import Counter

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from adaptlm.data.schema import Example


class DiversityScorer:
    """Category-aware and embedding-cluster-aware saturation penalty."""

    def __init__(self, n_clusters: int = 12, category_weight: float = 0.5):
        self.n_clusters = n_clusters
        self.category_weight = category_weight

    def score(self, candidates: list[Example], selected: list[Example]) -> dict[str, float]:
        if not candidates:
            return {}
        cat_count = Counter(e.category for e in selected)
        n_cat = max(len({e.category for e in candidates + selected}), 1)
        cat_scores = {
            e.example_id: 1.0 / (1.0 + cat_count.get(e.category, 0) / max(n_cat, 1))
            for e in candidates
        }
        texts = [f"{e.input} => {e.target}" for e in candidates + selected]
        vec = TfidfVectorizer(max_features=20000).fit_transform(texts)
        k = min(self.n_clusters, len(texts))
        labels = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(vec)
        c_labels = labels[: len(candidates)]
        s_labels = labels[len(candidates) :]
        sel_cluster = Counter(s_labels)
        n_cluster = max(k, 1)
        cluster_scores = {
            e.example_id: 1.0 / (1.0 + sel_cluster.get(int(c_labels[i]), 0) / n_cluster)
            for i, e in enumerate(candidates)
        }
        return {
            e.example_id: float(
                self.category_weight * cat_scores[e.example_id]
                + (1 - self.category_weight) * cluster_scores[e.example_id]
            )
            for e in candidates
        }
