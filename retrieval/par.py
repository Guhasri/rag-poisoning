"""
Provenance-Aware Retriever (PAR) with Cross-Modal Conflict Resolution (CMCR).
Ranking: score = alpha * Rel + (1 - alpha) * Real, penalized by conflict C.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from data.dataset import MultimodalItem
from retrieval.embeddings import MultimodalEmbedder, cosine_similarity


def conflict_score(e_t: np.ndarray, e_i: np.ndarray) -> np.ndarray:
    """
    Cross-modal conflict: C = 1 - similarity(e_t, e_i).
    Higher C => more disagreement between text and image streams.
    e_t, e_i: (N, dim). Returns (N,).
    """
    sim = np.einsum("nd,nd->n", e_t, e_i)
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def reality_score(is_authentic_list: List[bool], conflict: np.ndarray) -> np.ndarray:
    """
    Reality Score: sigma(f(d)). We use authenticity label + (1 - conflict) as proxy for f(d).
    Real = sigmoid(authenticity_signal - conflict).
    """
    auth = np.array([1.0 if a else 0.0 for a in is_authentic_list], dtype=np.float32)
    # Without labels at inference we'd use a classifier; here we have ground truth for eval.
    raw = auth - conflict
    sigma = 1.0 / (1.0 + np.exp(-np.clip(raw * 2, -10, 10)))
    return sigma


class ProvenanceAwareRetriever:
    """
    PAR: rank by alpha * Rel + (1 - alpha) * Real, with conflict penalty.
    """

    def __init__(
        self,
        embedder: MultimodalEmbedder,
        alpha: float = 0.7,
        conflict_threshold: float = 0.5,
        use_ground_truth_authenticity: bool = True,
    ):
        self.embedder = embedder
        self.alpha = alpha
        self.conflict_threshold = conflict_threshold
        self.use_ground_truth_authenticity = use_ground_truth_authenticity
        self._items: List[MultimodalItem] = []
        self._e_t: Optional[np.ndarray] = None
        self._e_i: Optional[np.ndarray] = None

    def index(self, items: List[MultimodalItem]) -> None:
        self._items = list(items)
        self._e_t, self._e_i = self.embedder.encode_documents(items)

    def rank(
        self,
        query: str,
        top_k: int = 5,
        conflict_penalty_weight: float = 1.0,
    ) -> List[Tuple[MultimodalItem, float]]:
        """
        Returns list of (item, score) sorted by descending score.
        score = alpha * Rel + (1-alpha) * Real - penalty * conflict
        """
        if not self._items:
            return []
        q = self.embedder.encode_query(query)
        q = np.asarray(q, dtype=np.float32)
        # Relevance: cosine similarity of query to text stream
        rel = cosine_similarity(self._e_t, q)
        rel = np.clip(rel, -1.0, 1.0)
        rel = (rel + 1.0) / 2.0  # map to [0,1]
        # Cross-modal conflict
        C = conflict_score(self._e_t, self._e_i)
        # Reality
        if self.use_ground_truth_authenticity:
            real = reality_score([it.is_authentic for it in self._items], C)
        else:
            real = 1.0 - C  # no labels: use consistency as proxy for reality
        # PAR score
        score = self.alpha * rel + (1.0 - self.alpha) * real - conflict_penalty_weight * C
        idx = np.argsort(-score)[:top_k]
        return [(self._items[i], float(score[i])) for i in idx]

    def rank_relevance_only(self, query: str, top_k: int = 5) -> List[Tuple[MultimodalItem, float]]:
        """
        Baseline: rank by relevance only (no provenance, no conflict).
        Returns list of (item, relevance_score) sorted descending.
        """
        if not self._items:
            return []
        q = self.embedder.encode_query(query)
        q = np.asarray(q, dtype=np.float32)
        rel = cosine_similarity(self._e_t, q)
        rel = np.clip(rel, -1.0, 1.0)
        rel = (rel + 1.0) / 2.0
        idx = np.argsort(-rel)[:top_k]
        return [(self._items[i], float(rel[i])) for i in idx]

    def get_conflict_scores(self) -> np.ndarray:
        """Return conflict C = 1 - sim(e_t, e_i) for each indexed item, same order as _items."""
        if self._e_t is None or self._e_i is None:
            return np.array([])
        return conflict_score(self._e_t, self._e_i)
