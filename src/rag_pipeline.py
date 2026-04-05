"""
RAG Pipeline — Retrieval-Augmented Generation orchestration.

Combines document retrieval, context assembly, and answer generation
simulation for knowledge-intensive question answering.
"""

from __future__ import annotations
import re
from typing import List, Dict, Any, Optional, Tuple
from .retriever import Document, BM25Retriever, TFIDFRetriever, CrossEncoderReranker, tokenize


class ContextAssembler:
    """Assembles retrieved documents into a prompt context."""

    def __init__(self, max_context_tokens: int = 512):
        self.max_context_tokens = max_context_tokens

    def assemble(
        self,
        query: str,
        documents: List[Tuple[Document, float]],
        citation_style: str = "numbered",
    ) -> Dict[str, Any]:
        """
        Assemble documents into a context string with citations.

        Returns a dict with 'context', 'citations', and 'token_count'.
        """
        context_parts = []
        citations = []
        token_count = 0

        for rank, (doc, score) in enumerate(documents, start=1):
            doc_tokens = len(doc.tokens)
            if token_count + doc_tokens > self.max_context_tokens:
                break
            if citation_style == "numbered":
                context_parts.append(f"[{rank}] {doc.content}")
            else:
                context_parts.append(doc.content)
            citations.append({
                "rank": rank,
                "doc_id": doc.doc_id,
                "score": round(score, 4),
                "content_snippet": doc.content[:100],
            })
            token_count += doc_tokens

        return {
            "query": query,
            "context": "\n\n".join(context_parts),
            "citations": citations,
            "token_count": token_count,
            "num_docs": len(citations),
        }


class AnswerGenerator:
    """
    Simulated answer generator for RAG pipeline.

    In production, this calls an LLM API with the assembled context.
    Here, we simulate answer generation by extracting key sentences.
    """

    def generate(
        self,
        query: str,
        context: str,
        max_answer_tokens: int = 100,
    ) -> Dict[str, Any]:
        """Generate an answer from context for the given query."""
        query_tokens = set(tokenize(query))
        sentences = re.split(r"[.!?]+", context)
        scored_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_tokens = set(tokenize(sent))
            overlap = len(query_tokens & sent_tokens)
            scored_sentences.append((sent, overlap))
        scored_sentences.sort(key=lambda x: x[1], reverse=True)

        answer_parts = []
        token_count = 0
        for sent, _ in scored_sentences:
            words = sent.split()
            if token_count + len(words) > max_answer_tokens:
                break
            answer_parts.append(sent)
            token_count += len(words)

        answer = ". ".join(answer_parts).strip()
        if answer and not answer.endswith("."):
            answer += "."

        return {
            "answer": answer or "Insufficient context to answer the query.",
            "token_count": token_count,
            "num_sentences": len(answer_parts),
        }

    def is_grounded(self, answer: str, context: str, threshold: float = 0.3) -> bool:
        """Check if answer tokens overlap sufficiently with context."""
        answer_tokens = set(tokenize(answer))
        context_tokens = set(tokenize(context))
        if not answer_tokens:
            return False
        overlap = len(answer_tokens & context_tokens) / len(answer_tokens)
        return overlap >= threshold


class RAGPipeline:
    """
    End-to-end RAG Pipeline orchestrator.

    Supports BM25 and TF-IDF retrieval backends with cross-encoder re-ranking.
    """

    def __init__(
        self,
        retriever_type: str = "bm25",
        top_k_retrieve: int = 10,
        top_k_rerank: int = 5,
        max_context_tokens: int = 512,
    ):
        if retriever_type == "bm25":
            self.retriever = BM25Retriever()
        elif retriever_type == "tfidf":
            self.retriever = TFIDFRetriever()
        else:
            raise ValueError(f"Unknown retriever type: {retriever_type}")
        self.reranker = CrossEncoderReranker()
        self.assembler = ContextAssembler(max_context_tokens=max_context_tokens)
        self.generator = AnswerGenerator()
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self._indexed = False

    def index_documents(self, documents: List[Document]) -> None:
        """Index a corpus of documents."""
        self.retriever.index(documents)
        self._indexed = True

    def query(self, question: str) -> Dict[str, Any]:
        """Run end-to-end RAG for a question."""
        if not self._indexed:
            raise RuntimeError("Pipeline not indexed. Call index_documents() first.")

        # Retrieve
        candidates = self.retriever.retrieve(question, top_k=self.top_k_retrieve)

        # Re-rank
        reranked = self.reranker.rerank(question, candidates, top_k=self.top_k_rerank)

        # Assemble context
        context_result = self.assembler.assemble(question, reranked)

        # Generate answer
        answer_result = self.generator.generate(question, context_result["context"])

        # Groundedness check
        grounded = self.generator.is_grounded(
            answer_result["answer"],
            context_result["context"],
        )

        return {
            "question": question,
            "answer": answer_result["answer"],
            "citations": context_result["citations"],
            "num_retrieved": len(candidates),
            "num_reranked": len(reranked),
            "grounded": grounded,
            "context_tokens": context_result["token_count"],
        }
