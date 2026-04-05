"""
Ranking Metrics — evaluation metrics for retrieval and ranking quality.

Implements NDCG, MRR, Precision@k, Recall@k, and MAP for evaluating
retrieval system performance.
"""

from __future__ import annotations
import math
from typing import List, Dict, Optional


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Precision@K: fraction of top-k retrieved that are relevant.

    Args:
        retrieved: ordered list of retrieved document IDs
        relevant: set of relevant document IDs
        k: cutoff rank
    """
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Recall@K: fraction of relevant documents in top-k retrieved.
    """
    if not relevant:
        return 1.0
    relevant_set = set(relevant)
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """
    Reciprocal Rank: 1/rank of the first relevant document.
    Returns 0 if no relevant document is found.
    """
    relevant_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: List[Dict]) -> float:
    """
    Mean Reciprocal Rank over multiple queries.

    Args:
        results: list of dicts with 'retrieved' and 'relevant' keys
    """
    if not results:
        return 0.0
    rr_sum = sum(
        reciprocal_rank(r["retrieved"], r["relevant"])
        for r in results
    )
    return rr_sum / len(results)


def dcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Discounted Cumulative Gain @ K.
    Binary relevance: 1 if relevant, 0 otherwise.
    """
    relevant_set = set(relevant)
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = 1.0 if doc_id in relevant_set else 0.0
        dcg += rel / math.log2(rank + 1)
    return dcg


def idcg_at_k(relevant: List[str], k: int) -> float:
    """Ideal DCG@K: assumes all top-k are relevant."""
    ideal_count = min(len(relevant), k)
    return sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ K.
    Returns float in [0, 1].
    """
    idcg = idcg_at_k(relevant, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / idcg


def average_precision(retrieved: List[str], relevant: List[str]) -> float:
    """
    Average Precision for a single query.
    """
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant_set)


def mean_average_precision(results: List[Dict]) -> float:
    """
    Mean Average Precision over multiple queries.
    """
    if not results:
        return 0.0
    ap_sum = sum(
        average_precision(r["retrieved"], r["relevant"])
        for r in results
    )
    return ap_sum / len(results)


def evaluate_retriever(
    queries: List[str],
    retrieved_lists: List[List[str]],
    relevant_lists: List[List[str]],
    k: int = 5,
) -> Dict[str, float]:
    """
    Full evaluation suite for a retriever.

    Returns dict with P@k, R@k, NDCG@k, MRR, and MAP.
    """
    assert len(queries) == len(retrieved_lists) == len(relevant_lists), \
        "queries, retrieved_lists, and relevant_lists must have equal length"

    p_at_k = sum(
        precision_at_k(ret, rel, k)
        for ret, rel in zip(retrieved_lists, relevant_lists)
    ) / len(queries)

    r_at_k = sum(
        recall_at_k(ret, rel, k)
        for ret, rel in zip(retrieved_lists, relevant_lists)
    ) / len(queries)

    ndcg = sum(
        ndcg_at_k(ret, rel, k)
        for ret, rel in zip(retrieved_lists, relevant_lists)
    ) / len(queries)

    mrr_results = [
        {"retrieved": ret, "relevant": rel}
        for ret, rel in zip(retrieved_lists, relevant_lists)
    ]

    map_results = [
        {"retrieved": ret, "relevant": rel}
        for ret, rel in zip(retrieved_lists, relevant_lists)
    ]

    return {
        f"P@{k}": round(p_at_k, 4),
        f"R@{k}": round(r_at_k, 4),
        f"NDCG@{k}": round(ndcg, 4),
        "MRR": round(mean_reciprocal_rank(mrr_results), 4),
        "MAP": round(mean_average_precision(map_results), 4),
    }
