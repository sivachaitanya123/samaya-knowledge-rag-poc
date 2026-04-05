"""Tests for rag_pipeline module."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.retriever import Document
from src.rag_pipeline import ContextAssembler, AnswerGenerator, RAGPipeline


CORPUS = [
    Document("doc1", "Machine learning models predict outcomes from training data using statistical algorithms and optimization"),
    Document("doc2", "Deep learning uses neural networks with many layers to learn complex representations from large datasets"),
    Document("doc3", "Natural language processing NLP enables computers to read understand and generate human language"),
    Document("doc4", "Retrieval augmented generation RAG combines document search with large language model generation for accurate answers"),
    Document("doc5", "Financial risk models use quantitative methods Monte Carlo simulation and market volatility to assess portfolio risk"),
]


# --- ContextAssembler tests ---

def test_assembler_basic():
    assembler = ContextAssembler(max_context_tokens=200)
    docs_with_scores = [(CORPUS[0], 0.9), (CORPUS[1], 0.7)]
    result = assembler.assemble("machine learning", docs_with_scores)
    assert "context" in result
    assert len(result["citations"]) > 0

def test_assembler_citation_count():
    assembler = ContextAssembler(max_context_tokens=500)
    docs_with_scores = [(d, 0.8) for d in CORPUS[:3]]
    result = assembler.assemble("learning", docs_with_scores)
    assert result["num_docs"] == 3

def test_assembler_token_limit():
    assembler = ContextAssembler(max_context_tokens=5)
    docs_with_scores = [(d, 0.9) for d in CORPUS]
    result = assembler.assemble("learning", docs_with_scores)
    assert result["token_count"] <= 20  # generous upper bound

def test_assembler_citation_has_doc_id():
    assembler = ContextAssembler()
    docs_with_scores = [(CORPUS[0], 0.95)]
    result = assembler.assemble("test", docs_with_scores)
    assert result["citations"][0]["doc_id"] == "doc1"


# --- AnswerGenerator tests ---

def test_generator_returns_answer():
    gen = AnswerGenerator()
    context = "Machine learning predicts outcomes. Neural networks learn features."
    result = gen.generate("machine learning", context)
    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0

def test_generator_empty_context():
    gen = AnswerGenerator()
    result = gen.generate("query", "")
    assert "Insufficient" in result["answer"]

def test_generator_grounded_true():
    gen = AnswerGenerator()
    answer = "machine learning predicts outcomes from data"
    context = "machine learning models predict outcomes from data using statistical algorithms"
    assert gen.is_grounded(answer, context)

def test_generator_grounded_false():
    gen = AnswerGenerator()
    answer = "quantum physics describes subatomic particles"
    context = "machine learning models predict outcomes from data"
    assert not gen.is_grounded(answer, context)


# --- RAGPipeline tests ---

def test_pipeline_bm25_init():
    pipe = RAGPipeline(retriever_type="bm25")
    assert pipe is not None

def test_pipeline_tfidf_init():
    pipe = RAGPipeline(retriever_type="tfidf")
    assert pipe is not None

def test_pipeline_invalid_retriever():
    with pytest.raises(ValueError):
        RAGPipeline(retriever_type="unknown")

def test_pipeline_not_indexed_raises():
    pipe = RAGPipeline()
    with pytest.raises(RuntimeError):
        pipe.query("test query")

def test_pipeline_query_returns_answer():
    pipe = RAGPipeline(retriever_type="bm25", top_k_retrieve=5, top_k_rerank=3)
    pipe.index_documents(CORPUS)
    result = pipe.query("What is retrieval augmented generation?")
    assert "answer" in result
    assert isinstance(result["answer"], str)

def test_pipeline_query_has_citations():
    pipe = RAGPipeline(retriever_type="bm25")
    pipe.index_documents(CORPUS)
    result = pipe.query("deep learning neural networks")
    assert "citations" in result
    assert len(result["citations"]) > 0

def test_pipeline_num_retrieved():
    pipe = RAGPipeline(top_k_retrieve=3, top_k_rerank=2)
    pipe.index_documents(CORPUS)
    result = pipe.query("financial risk")
    assert result["num_retrieved"] <= 3

def test_pipeline_tfidf_query():
    pipe = RAGPipeline(retriever_type="tfidf")
    pipe.index_documents(CORPUS)
    result = pipe.query("natural language processing")
    assert result["answer"] != ""
