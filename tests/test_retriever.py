"""Tests for retriever module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.retriever import Document, BM25Retriever, TFIDFRetriever, CrossEncoderReranker, tokenize


CORPUS = [
    Document("doc1", "Machine learning models predict outcomes from data using statistical algorithms"),
    Document("doc2", "Deep learning neural networks learn representations through gradient descent"),
    Document("doc3", "Natural language processing enables machines to understand human text"),
    Document("doc4", "Retrieval augmented generation combines search with language model generation"),
    Document("doc5", "Financial risk assessment uses quantitative models and market data"),
]


# --- tokenize tests ---

def test_tokenize_basic():
    tokens = tokenize("Hello World!")
    assert "hello" in tokens
    assert "world" in tokens

def test_tokenize_lowercase():
    assert tokenize("NLP")[0] == "nlp"

def test_tokenize_empty():
    assert tokenize("") == []


# --- Document tests ---

def test_document_tokens():
    doc = Document("d1", "Hello world machine learning")
    assert "machine" in doc.tokens

def test_document_token_counts():
    doc = Document("d1", "cat cat dog")
    assert doc.token_counts["cat"] == 2

def test_document_repr():
    doc = Document("d1", "sample text")
    assert "d1" in repr(doc)


# --- BM25Retriever tests ---

def test_bm25_returns_results():
    r = BM25Retriever()
    r.index(CORPUS)
    results = r.retrieve("machine learning", top_k=3)
    assert len(results) == 3

def test_bm25_top_result_relevant():
    r = BM25Retriever()
    r.index(CORPUS)
    results = r.retrieve("retrieval augmented generation", top_k=1)
    assert results[0][0].doc_id == "doc4"

def test_bm25_scores_descending():
    r = BM25Retriever()
    r.index(CORPUS)
    results = r.retrieve("neural networks", top_k=5)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)

def test_bm25_empty_corpus():
    r = BM25Retriever()
    r.index([])
    results = r.retrieve("query", top_k=3)
    assert results == []

def test_bm25_score_positive_for_match():
    r = BM25Retriever()
    r.index(CORPUS)
    doc = CORPUS[0]
    score = r.score("machine learning", doc)
    assert score > 0


# --- TFIDFRetriever tests ---

def test_tfidf_returns_results():
    r = TFIDFRetriever()
    r.index(CORPUS)
    results = r.retrieve("natural language processing", top_k=3)
    assert len(results) == 3

def test_tfidf_top_result_nlp():
    r = TFIDFRetriever()
    r.index(CORPUS)
    results = r.retrieve("natural language processing text", top_k=1)
    assert results[0][0].doc_id == "doc3"

def test_tfidf_scores_in_01():
    r = TFIDFRetriever()
    r.index(CORPUS)
    results = r.retrieve("learning", top_k=5)
    for _, score in results:
        assert 0.0 <= score <= 1.0


# --- CrossEncoderReranker tests ---

def test_reranker_returns_reranked():
    bm25 = BM25Retriever()
    bm25.index(CORPUS)
    candidates = bm25.retrieve("deep learning neural", top_k=5)
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank("deep learning neural", candidates, top_k=3)
    assert len(reranked) == 3

def test_reranker_descending_order():
    bm25 = BM25Retriever()
    bm25.index(CORPUS)
    candidates = bm25.retrieve("financial risk", top_k=5)
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank("financial risk", candidates)
    scores = [s for _, s in reranked]
    assert scores == sorted(scores, reverse=True)

def test_reranker_no_candidates():
    reranker = CrossEncoderReranker()
    result = reranker.rerank("query", [])
    assert result == []
