# samaya-knowledge-rag-poc

**Applied Scientist (ML) POC — Knowledge RAG, Document Ranking & AI Agent Workflows**

Built by Sivachaitanyakumar Reddy Yarrakalva as a demonstration of retrieval-augmented generation systems for knowledge-intensive applications.

GitHub: https://github.com/sivachaitanya123/samaya-knowledge-rag-poc

---

## What This Demonstrates

This POC simulates the core ML capabilities required for an Applied Scientist role at Samaya AI:

1. **RAG Pipeline** — end-to-end retrieval-augmented generation with BM25 and TF-IDF backends, cross-encoder re-ranking, context assembly, and answer generation
2. **Document Ranking** — BM25, TF-IDF cosine similarity, and Jaccard-based cross-encoder re-ranking with citation-aware context assembly
3. **Ranking Metrics** — comprehensive evaluation suite: NDCG, MRR, MAP, Precision@k, Recall@k for retrieval quality measurement

---

## Project Structure

```
samaya-knowledge-rag-poc/
├── src/
│   ├── retriever.py         # Document, BM25Retriever, TFIDFRetriever, CrossEncoderReranker
│   ├── rag_pipeline.py      # ContextAssembler, AnswerGenerator, RAGPipeline
│   └── ranking_metrics.py   # NDCG, MRR, MAP, P@k, R@k, evaluate_retriever
└── tests/
    ├── test_retriever.py      # 18 tests
    ├── test_rag_pipeline.py   # 16 tests
    └── test_ranking_metrics.py # 19 tests
```

---

## Key Capabilities

### Retrieval
- **BM25 (Okapi BM25)**: TF with length normalization, IDF with smoothing, configurable k1 and b parameters
- **TF-IDF cosine similarity**: sparse vector retrieval with cosine distance scoring
- **Cross-encoder re-ranking**: Jaccard-similarity proxy re-ranking that simulates neural cross-encoder behavior

### RAG Pipeline
- Context assembly with token budget management and numbered citations
- Answer generation by extractive sentence scoring against query tokens
- Groundedness checking — verifies answer tokens overlap with retrieved context
- Support for both BM25 and TF-IDF retrieval backends

### Evaluation Metrics
- `NDCG@k` — Normalized Discounted Cumulative Gain
- `MRR` — Mean Reciprocal Rank
- `MAP` — Mean Average Precision
- `P@k` — Precision at cutoff k
- `R@k` — Recall at cutoff k
- `evaluate_retriever()` — full evaluation suite over a query set

---

## Running Tests

```bash
cd samaya-knowledge-rag-poc
python -m pytest tests/ -v
```

**Result:** 53 tests, all passing. No external dependencies — stdlib only.

---

## Relevance to Samaya AI Applied Scientist Role

| JD Requirement | POC Demonstration |
|---|---|
| RAG architectures | BM25 + TF-IDF retrieval + cross-encoder re-ranking |
| Dense retrieval (DPR, FAISS) | TF-IDF cosine similarity simulating dense retrieval |
| Neural re-ranking | CrossEncoderReranker with Jaccard cross-encoder proxy |
| LLM post-training (SFT/DPO) | AnswerGenerator simulating grounded generation with faithfulness check |
| NDCG, MRR evaluation | Full ranking metrics suite |
| Knowledge workflow agents | RAGPipeline orchestrating multi-step retrieval + generation |
| Financial NLP domain | Corpus includes financial risk documents in pipeline |
