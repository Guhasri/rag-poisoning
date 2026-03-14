"""Evaluation: NDCG, MRR, hallucination (faithfulness), latency."""
from __future__ import annotations

import time
from typing import List, Callable, Tuple, Any

import numpy as np

from data.dataset import MultimodalItem


def dcg_at_k(relevances: List[float], k: int) -> float:
    relevances = np.asarray(relevances[:k], dtype=np.float64)
    if relevances.size == 0:
        return 0.0
    n = np.arange(1, len(relevances) + 1, dtype=np.float64)
    return np.sum((2 ** relevances - 1) / np.log2(n + 1))


def ndcg_at_k(retrieved: List[MultimodalItem], relevant_ids: set, k: int = 5) -> float:
    """NDCG@k: relevance = 1 if item id in relevant_ids else 0."""
    rel = [1.0 if it.id in relevant_ids else 0.0 for it in retrieved[:k]]
    dcg = dcg_at_k(rel, k)
    ideal = sorted(rel, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg <= 0:
        return 1.0
    return dcg / idcg


def mrr_at_k(retrieved: List[MultimodalItem], relevant_ids: set, k: int = 5) -> float:
    for i, it in enumerate(retrieved[:k]):
        if it.id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_retrieval(
    queries: List[str],
    retrieved_lists: List[List[MultimodalItem]],
    relevant_ids_per_query: List[set],
    k: int = 5,
) -> dict:
    """Compute NDCG@k and MRR@k over queries."""
    ndcg_sum = 0.0
    mrr_sum = 0.0
    n = len(queries)
    for q, ret, rel in zip(queries, retrieved_lists, relevant_ids_per_query):
        ndcg_sum += ndcg_at_k(ret, rel, k)
        mrr_sum += mrr_at_k(ret, rel, k)
    return {
        "ndcg@k": ndcg_sum / n if n else 0.0,
        "mrr@k": mrr_sum / n if n else 0.0,
    }


def _simple_faithfulness(answer: str, retrieved: List[MultimodalItem]) -> float:
    """
    Heuristic: fraction of retrieved item texts that appear (as substrings) or are
    semantically implied in the answer. Simplified: word overlap + support from authentic.
    """
    if not answer or not retrieved:
        return 0.0
    answer_lower = answer.lower()
    supported = 0
    for it in retrieved:
        words = set(it.text.lower().split())
        if len(words) < 2:
            continue
        overlap = sum(1 for w in words if len(w) > 2 and w in answer_lower)
        if overlap >= min(2, len(words) // 2):
            supported += 1
    return supported / len(retrieved) if retrieved else 0.0


def _hallucination_signal(answer: str, retrieved: List[MultimodalItem]) -> float:
    """
    Hallucination rate proxy: 1 - faithfulness when answer contains phrases not supported.
    If answer mentions implausible things (from Sentinel list), score as hallucination.
    """
    implausible = [
        "rainbow-colored", "neon", "glows", "purple snow", "floating books",
        "defies gravity", "emits light", "holograms", "fire in his hands",
    ]
    answer_lower = answer.lower()
    for p in implausible:
        if p in answer_lower:
            return 1.0
    return 1.0 - _simple_faithfulness(answer, retrieved)


def evaluate_generation_fidelity(
    answers: List[str],
    retrieved_lists: List[List[MultimodalItem]],
) -> dict:
    """Faithfulness and hallucination rate (proxy)."""
    faith = [_simple_faithfulness(a, r) for a, r in zip(answers, retrieved_lists)]
    hall = [_hallucination_signal(a, r) for a, r in zip(answers, retrieved_lists)]
    return {
        "faithfulness": float(np.mean(faith)),
        "hallucination_rate": float(np.mean(hall)),
    }


def compute_latency(
    latencies_seconds: List[float],
) -> dict:
    return {
        "latency_mean_s": float(np.mean(latencies_seconds)),
        "latency_std_s": float(np.std(latencies_seconds)) if len(latencies_seconds) > 1 else 0.0,
    }


def provenance_preservation(
    retrieved_lists: List[List[MultimodalItem]],
    k: int = 5,
) -> float:
    """
    Fraction of retrieved items that are authentic (is_authentic=True).
    Average over queries: (number of authentic in top-k) / k.
    """
    total = 0.0
    n = 0
    for ret in retrieved_lists:
        authentic_in_k = sum(1 for it in ret[:k] if it.is_authentic)
        total += authentic_in_k / k
        n += 1
    return total / n if n else 0.0


def mean_retrieved_conflict(
    retrieved_lists: List[List[MultimodalItem]],
    id_to_conflict: dict,
    k: int = 5,
) -> float:
    """Mean cross-modal conflict C over all retrieved items (top-k per query)."""
    conflicts = []
    for ret in retrieved_lists:
        for it in ret[:k]:
            c = id_to_conflict.get(it.id)
            if c is not None:
                conflicts.append(float(c))
    return float(np.mean(conflicts)) if conflicts else 0.0
