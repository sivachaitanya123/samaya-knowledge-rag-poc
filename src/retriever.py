"""
Retriever — dense retrieval and re-ranking for knowledge-intensive QA.

Implements BM25-style sparse retrieval, TF-IDF dense retrieval simulation,
and cross-encoder re-ranking for Retrieval-Augmented Generation (RAG) pipelines.
Uses only Python stdlib.
"""

from __future__ import annotations
import math
import re
from typing import List, Dict, Tuple, Optional
from collections import Counter


def tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r"\w+", text.lower())


class Document:
    """Represents a document in the knowledge corpus."""

    def __init__(self, doc_id: str, content: str, metadata: Optional[Dict] = None):
        self.doc_id = doc_id
        self.content = content
        self.metadata = metadata or {}
        self.tokens = tokenize(content)
        self.token_counts: Counter = Counter(self.tokens)

    def __repr__(self) -> str:
        return f"Document(id={self.doc_id!r}, len={len(self.tokens)})"


class BM25Retriever:
    """
    BM25 (Okapi BM25) retrieval model.

    Scores documents by term frequency and inverse document frequency
    with length normalization.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[Document] = []
        self._idf: Dict[str, float] = {}
        self._avg_doc_len: float = 0.0

    def index(self, documents: List[Document]) -> None:
        """Index a collection of documents."""
        self.documents = documents
        n = len(documents)
        if n == 0:
            return
        total_len = sum(len(d.tokens) for d in documents)
        self._avg_doc_len = total_len / n

        # Compute IDF for each term
        df: Counter = Counter()
        for doc in documents:
            for term in set(doc.tokens):
                df[term] += 1

        self._idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }

    def score(self, query: str, doc: Document) -> float:
        """Compute BM25 score for a query-document pair."""
        query_tokens = tokenize(query)
        doc_len = len(doc.tokens)
        score = 0.0
        for term in query_tokens:
            idf = self._idf.get(term, 0.0)
            tf = doc.token_counts.get(term, 0)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / max(1, self._avg_doc_len))
            score += idf * (numerator / denominator)
        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Retrieve top-k documents for a query."""
        scored = [(doc, self.score(query, doc)) for doc in self.documents]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class TFIDFRetriever:
    """TF-IDF retrieval model with cosine similarity."""

    def __init__(self):
        self.documents: List[Document] = []
        self._idf: Dict[str, float] = {}
        self._tfidf_vecs: List[Dict[str, float]] = []

    def _compute_tfidf(self, doc: Document) -> Dict[str, float]:
        """Compute TF-IDF vector for a document."""
        n_tokens = len(doc.tokens)
        if n_tokens == 0:
            return {}
        vec = {}
        for term, count in doc.token_counts.items():
            tf = count / n_tokens
            idf = self._idf.get(term, 0.0)
            vec[term] = tf * idf
        return vec

    def index(self, documents: List[Document]) -> None:
        self.documents = documents
        n = len(documents)
        if n == 0:
            return
        df: Counter = Counter()
        for doc in documents:
            for term in set(doc.tokens):
                df[term] += 1
        self._idf = {
            term: math.log(n / freq)
            for term, freq in df.items()
        }
        self._tfidf_vecs = [self._compute_tfidf(doc) for doc in documents]

    def _cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """Compute cosine similarity between two sparse vectors."""
        common = set(vec1) & set(vec2)
        dot = sum(vec1[t] * vec2[t] for t in common)
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Retrieve top-k documents by TF-IDF cosine similarity."""
        query_doc = Document("query", query)
        query_vec = self._compute_tfidf(query_doc)
        scored = [
            (doc, self._cosine_similarity(query_vec, vec))
            for doc, vec in zip(self.documents, self._tfidf_vecs)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class CrossEncoderReranker:
    """
    Simulated cross-encoder re-ranker.

    In production, this wraps a fine-tuned BERT cross-encoder.
    Here, we simulate re-ranking by computing richer text overlap features.
    """

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: Optional[int] = None,
    ) -> List[Tuple[Document, float]]:
        """Re-rank candidates using cross-encoder features."""
        query_tokens = set(tokenize(query))
        reranked = []
        for doc, initial_score in candidates:
            doc_tokens = set(doc.tokens)
            # Jaccard similarity as cross-encoder proxy
            if query_tokens | doc_tokens:
                jaccard = len(query_tokens & doc_tokens) / len(query_tokens | doc_tokens)
            else:
                jaccard = 0.0
            # Combine initial score with cross-encoder proxy
            combined = 0.6 * initial_score + 0.4 * jaccard
            reranked.append((doc, round(combined, 6)))
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k] if top_k else reranked
