"""Hybrid retrieval combining sparse BM25 and dense vector search.

Key concepts for learning:
- Hybrid search merges complementary strengths:
  - Sparse (BM25): exact error codes, IDs, product names, rare keywords.
  - Dense (embeddings): semantic meaning, synonyms, paraphrased questions.
- Fusion strategies implemented from scratch:
  - Score normalization (min-max, z-score, L2) + weighted score fusion.
  - Rank-based fusion: Reciprocal Rank Fusion (RRF) & weighted RRF.
"""
