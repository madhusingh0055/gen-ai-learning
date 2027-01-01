"""Document ingestion and chunking pipeline for CloudDesk RAG.

Key concepts for learning:
- Document ingestion turns raw files (PDF, Markdown, TXT, JSON) into clean,
  split, metadata-rich chunks ready for embedding and vector storage.
- Good chunking balances **retrieval granularity** (small enough to stay
  focused) against **context quality** (large enough to preserve complete rules
  and exceptions without losing meaning at chunk boundaries).
"""
