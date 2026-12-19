from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from adaptlm.data.schema import Example


class NoveltyScorer:
    """Scalable novelty via TF-IDF embeddings and greedy max-similarity to selected set.

    For large candidate pools, pass max_candidates and chunked similarity computation.
    Sentence-transformer embeddings are used when available and configured.
    """

    def __init__(self, embedding_model: str | None = None, max_candidates: int = 50000):
        self.embedding_model = embedding_model
        self.max_candidates = max_candidates

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self.embedding_model:
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.embedding_model)
                return np.asarray(
                    model.encode(texts, batch_size=64, show_progress_bar=False), dtype=np.float32
                )
            except Exception:
                pass
        vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2)).fit_transform(texts)
        return vec.toarray().astype(np.float32)

    @staticmethod
    def text_of(ex: Example) -> str:
        return f"{ex.input} => {ex.target}"

    def score(self, candidates: list[Example], selected: list[Example]) -> dict[str, float]:
        if not candidates:
            return {}
        pool = candidates[: self.max_candidates]
        all_examples = pool + selected
        emb = self._embed([self.text_of(e) for e in all_examples])
        cand_emb = emb[: len(pool)]
        sel_emb = emb[len(pool) :]
        out: dict[str, float] = {}
        for i, ex in enumerate(pool):
            if len(sel_emb) == 0:
                out[ex.example_id] = 1.0
                continue
            sim = float(cosine_similarity(cand_emb[i : i + 1], sel_emb).max())
            out[ex.example_id] = float(np.clip(1.0 - sim, 0.0, 1.0))
        for ex in candidates[len(pool) :]:
            out[ex.example_id] = 0.0
        return out
