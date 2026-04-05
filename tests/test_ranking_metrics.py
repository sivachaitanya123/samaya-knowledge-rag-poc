"""Tests for ranking_metrics module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    dcg_at_k,
    idcg_at_k,
    ndcg_at_k,
    average_precision,
    mean_average_precision,
    evaluate_retriever,
)


# --- precision_at_k ---

def test_precision_at_k_perfect():
    assert precision_at_k(["d1", "d2", "d3"], ["d1", "d2", "d3"], k=3) == pytest.approx(1.0)

def test_precision_at_k_zero():
    assert precision_at_k(["d1", "d2"], ["d3", "d4"], k=2) == pytest.approx(0.0)

def test_precision_at_k_partial():
    assert precision_at_k(["d1", "d2", "d3"], ["d1", "d3"], k=3) == pytest.approx(2/3, abs=0.01)


# --- recall_at_k ---

def test_recall_at_k_perfect():
    assert recall_at_k(["d1", "d2"], ["d1", "d2"], k=2) == pytest.approx(1.0)

def test_recall_at_k_partial():
    assert recall_at_k(["d1", "d2", "d3"], ["d1", "d4"], k=3) == pytest.approx(0.5)

def test_recall_at_k_empty_relevant():
    assert recall_at_k(["d1"], [], k=1) == pytest.approx(1.0)


# --- reciprocal_rank ---

def test_reciprocal_rank_first():
    assert reciprocal_rank(["d1", "d2"], ["d1"]) == pytest.approx(1.0)

def test_reciprocal_rank_second():
    assert reciprocal_rank(["d2", "d1"], ["d1"]) == pytest.approx(0.5)

def test_reciprocal_rank_not_found():
    assert reciprocal_rank(["d2", "d3"], ["d1"]) == pytest.approx(0.0)


# --- MRR ---

def test_mrr_perfect():
    results = [{"retrieved": ["d1", "d2"], "relevant": ["d1"]}] * 3
    assert mean_reciprocal_rank(results) == pytest.approx(1.0)

def test_mrr_empty():
    assert mean_reciprocal_rank([]) == pytest.approx(0.0)


# --- NDCG ---

def test_ndcg_perfect():
    retrieved = ["d1", "d2", "d3"]
    relevant = ["d1", "d2", "d3"]
    assert ndcg_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)

def test_ndcg_zero():
    retrieved = ["d4", "d5"]
    relevant = ["d1", "d2"]
    assert ndcg_at_k(retrieved, relevant, k=2) == pytest.approx(0.0)

def test_ndcg_partial():
    retrieved = ["d1", "d4", "d2"]
    relevant = ["d1", "d2"]
    score = ndcg_at_k(retrieved, relevant, k=3)
    assert 0.0 < score < 1.0

def test_idcg_empty_relevant():
    assert idcg_at_k([], 5) == pytest.approx(0.0)


# --- Average Precision ---

def test_ap_perfect():
    assert average_precision(["d1", "d2"], ["d1", "d2"]) == pytest.approx(1.0)

def test_ap_zero():
    assert average_precision(["d3"], ["d1"]) == pytest.approx(0.0)

def test_ap_empty_relevant():
    assert average_precision(["d1"], []) == pytest.approx(0.0)


# --- evaluate_retriever ---

def test_evaluate_retriever_all_keys():
    queries = ["q1", "q2"]
    retrieved = [["d1", "d2", "d3"], ["d4", "d5", "d6"]]
    relevant = [["d1", "d3"], ["d4"]]
    metrics = evaluate_retriever(queries, retrieved, relevant, k=3)
    assert "P@3" in metrics
    assert "R@3" in metrics
    assert "NDCG@3" in metrics
    assert "MRR" in metrics
    assert "MAP" in metrics

def test_evaluate_retriever_values_in_range():
    queries = ["q1"]
    retrieved = [["d1", "d2"]]
    relevant = [["d1"]]
    metrics = evaluate_retriever(queries, retrieved, relevant, k=2)
    for val in metrics.values():
        assert 0.0 <= val <= 1.0
