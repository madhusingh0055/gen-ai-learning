"""Sparse (lexical) retrieval implemented from scratch: Inverted Index, TF-IDF & BM25.

Key concepts for learning:
- Information retrieval (IR):
  - Finding the most relevant documents for a query inside a collection.
- Lexical (sparse) vs. dense retrieval:
  - Sparse vectors have one slot per vocabulary word (mostly zeros) and excel
    at exact identifiers like `ERR-401`, `PAY-102`, and `cust_001`.
  - Dense vectors capture semantic meaning and paraphrases (e.g., "money
    deducted twice" -> "duplicate payment").
"""
