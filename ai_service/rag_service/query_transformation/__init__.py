"""Query transformation techniques for Advanced RAG.

Key concepts for learning:
- Query transformation improves what we *search with* before retrieval runs.
- Six complementary techniques (alternative strategies, not always chained):
  - Query rewriting: turns informal/messy questions into one clear query.
  - Multi-Query: expands one question into multiple search perspectives + RRF.
  - HyDE: embeds a hypothetical answer passage to match document space.
  - Step-Back: asks a broader conceptual question for background context.
  - Decomposition: breaks multi-part questions into independent subquestions.
  - Contextualization: turns conversational follow-ups into standalone queries.
- Query drift: when a transformation unintentionally drops identifiers or alters
  the user's original intent.
- Cost vs. quality: every extra transformation adds an LLM call and latency, so
  do not run every technique blindly on every query.
"""
