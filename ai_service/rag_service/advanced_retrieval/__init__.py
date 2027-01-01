"""Advanced retrieval: bi-encoder, cross-encoder reranking, MMR, and deduplication.

Key concepts for learning:
- Two-stage retrieval:
  - Stage 1 (Candidate generation): Fast bi-encoder + BM25 (RRF) pulls top ~20
    candidates with high recall.
  - Stage 2 (Reranking): Slower but more accurate cross-encoder jointly reads
    each (query, passage) pair to promote the best top ~5 chunks.
- Important limitation:
  - A reranker can only reorder candidates from Stage 1—it CANNOT recover a
    relevant document that Stage 1 missed.
"""
