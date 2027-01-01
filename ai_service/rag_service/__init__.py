"""Embeddings, similarity metrics, and semantic search from scratch.

Key concepts for learning:
- Embeddings:
  - Dense numeric vectors representing the semantic meaning of text.
- Tokens vs. embeddings:
  - Tokens are discrete IDs representing word pieces fed into a model.
  - Embeddings are continuous floating-point vectors capturing meaning so
    similar ideas sit close together in vector space.
- Embedding models vs. generative models:
  - Generative models predict the next text token.
  - Embedding models map text into a fixed-length vector (e.g., 1024 floats).
"""
