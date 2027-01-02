"""Pydantic schemas and enums for structured intent classification outputs.

Key concepts for learning:
- Structured vs. unstructured outputs:
  - Unstructured output is free-form text (great for chat replies).
  - Structured output is validated JSON matching a strict schema so code can
    safely branch, route tickets, or store fields without fragile regex parsing.
- Enums:
  - Restrict string fields to an explicit list of allowed values (e.g. only
    known intents/priorities/sentiments), preventing typos and invented labels.
- Pydantic validation:
  - Checks types, required keys, non-empty strings, and allowed enum values.
  - Setting extra="forbid" rejects unexpected/hallucinated fields added by the LLM.
- Output hallucination:
  - An LLM may invent plausible-looking fields, categories, or details not in
    the schema or message; strict validation catches structural hallucinations.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Intent(str, Enum):
    ACCOUNT = "account"
    BILLING = "billing"
    REFUND = "refund"
    SUBSCRIPTION = "subscription"
    TECHNICAL = "technical"
    GENERAL = "general"
    UNKNOWN = "unknown"


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["I was charged twice for my subscription."],
    )


class ClassificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    sub_intent: str = Field(min_length=1, examples=["duplicate_payment"])
    priority: Priority
    sentiment: Sentiment
    summary: str = Field(
        min_length=1,
        examples=["Customer reports a duplicate subscription charge."],
    )
    requires_action: bool

    @field_validator("sub_intent", "summary")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned


class ToolChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["What subscription plan does customer cust_001 have?"],
    )


class ToolUsed(BaseModel):
    name: str
    arguments: dict[str, Any]


class ToolChatResponse(BaseModel):
    response: str
    tools_used: list[ToolUsed]


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=[
            "Investigate whether customer cust_001 was charged twice and whether a refund already exists."
        ],
    )
    include_trace: bool = False


class AgentTraceStep(BaseModel):
    iteration: int
    selected_tool: Optional[str] = None
    tool_arguments: Optional[dict[str, Any]] = None
    tool_status: str
    latency_ms: Optional[float] = None
    token_usage: Optional[dict[str, int]] = None
    termination_reason: Optional[str] = None


class AgentResponse(BaseModel):
    response: str
    iterations: int
    tools_used: list[str]
    status: Literal["completed", "max_iterations_reached", "max_tool_executions_reached"]
    termination_reason: str
    trace: Optional[list[AgentTraceStep]] = None


class LangChainMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["How can you help me?"])


class LangChainTextResponse(BaseModel):
    response: str


class LangChainBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[str] = Field(
        min_length=1,
        examples=[
            [
                "I forgot my password.",
                "I want a refund.",
                "My application is crashing.",
            ]
        ],
    )


class LangChainBatchResponse(BaseModel):
    responses: list[str]


class ParallelAnalysisResponse(BaseModel):
    message: str
    intent: str
    priority: str
    sentiment: str
    summary: str


class RouteResponse(BaseModel):
    message: str
    intent: str
    priority: str
    route: str
    response: str


class ComplaintAnalysisResponse(BaseModel):
    message: str
    intent: str
    sentiment: str
    priority: str
    summary: str
    response: str
    route: str


class BenchmarkResponse(BaseModel):
    message: str
    sequential_ms: float
    parallel_ms: float
    speedup: float
    results: dict[str, Any]
    sequential_intent: str
    sequential_sentiment: str
    sequential_summary_preview: str


class LangChainToolsResponse(BaseModel):
    response: str
    tools_used: list[ToolUsed]
    execution_time_ms: float


class LangChainAgentResponse(BaseModel):
    response: str
    tools_used: list[str]
    model_calls: int
    execution_time_ms: float
    status: Literal["completed", "max_model_calls_reached", "max_tool_calls_reached"]
    total_tokens: Optional[int] = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, examples=["I was charged twice."])


class EmbeddingResponse(BaseModel):
    dimensions: int
    magnitude: float
    embedding: list[float]


class SimilarityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text1: str = Field(min_length=1, examples=["I forgot my password."])
    text2: str = Field(min_length=1, examples=["How can I reset my login credentials?"])


class SimilarityResponse(BaseModel):
    dimensions: int
    cosine_similarity: float
    euclidean_distance: float
    dot_product: float


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["My money was deducted twice."])
    top_k: int = Field(default=3, ge=1, le=30)
    metric: Literal["cosine", "dot", "euclidean"] = "cosine"


class SemanticSearchResult(BaseModel):
    rank: int
    id: str
    category: str
    title: str
    content: str
    score: float
    metric: Literal["cosine", "dot", "euclidean"]


class KeywordSearchResult(BaseModel):
    rank: int
    id: str
    category: str
    title: str
    content: str
    overlap_count: int
    score: float


class SemanticSearchResponse(BaseModel):
    query: str
    metric: Literal["cosine", "dot", "euclidean"]
    results: list[SemanticSearchResult]


class KeywordSearchResponse(BaseModel):
    query: str
    results: list[KeywordSearchResult]


class CompareSearchResponse(BaseModel):
    query: str
    metric: Literal["cosine", "dot", "euclidean"]
    top_k: int
    keyword_results: list[KeywordSearchResult]
    semantic_results: list[SemanticSearchResult]


class VectorIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_reindex: bool = False


class VectorIndexResponse(BaseModel):
    collection: str
    embedding_model: str
    dimensions: int
    indexed_count: int
    total_points: int
    duration_ms: float


class VectorCollectionsResponse(BaseModel):
    collections: list[str]


class VectorCollectionInfoResponse(BaseModel):
    collection: str
    exists: bool
    points_count: int
    vector_size: Optional[int] = None
    distance: Optional[str] = None
    embedding_model: Optional[str] = None
    status: Optional[str] = None


class VectorSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["I was charged twice."])
    top_k: int = Field(default=3, ge=1, le=30)
    category: Optional[str] = Field(default=None, examples=["billing"])
    categories: Optional[list[str]] = None
    document_id: Optional[str] = None
    exclude_categories: Optional[list[str]] = None


class VectorSearchResult(BaseModel):
    document_id: str
    title: str
    category: str
    content: str
    score: float
    rank: int


class VectorSearchResponse(BaseModel):
    query: str
    results: list[VectorSearchResult]


class VectorDocumentResponse(BaseModel):
    point_id: str
    document_id: str
    title: Optional[str] = None
    category: Optional[str] = None
    content: Optional[str] = None
    payload: dict[str, Any]


class VectorDeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    message: str


class VectorCompareResponse(BaseModel):
    query: str
    top_k: int
    category: Optional[str] = None
    embedding_ms: float
    bruteforce_ms: float
    qdrant_ms: float
    bruteforce_ids: list[str]
    qdrant_ids: list[str]
    bruteforce_scores: list[float]
    qdrant_scores: list[float]
    overlap_count: int
    overlap_ids: list[str]
    note: str


class RagSource(BaseModel):
    document_id: str
    title: str
    category: str = ""
    score: float


class RagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["What happens if I am charged twice?"])
    top_k: int = Field(default=3, ge=1, le=30)
    score_threshold: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    category: Optional[str] = None
    max_context_chars: int = Field(default=3000, ge=50, le=20000)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class RagChatResponse(BaseModel):
    answer: str
    sources: list[RagSource]
    cited_sources: list[RagSource]
    unsupported_citations: list[str]
    insufficient_context: bool
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    token_usage: Optional[dict[str, int]] = None


class RagRetrieveResponse(BaseModel):
    query: str
    documents: list[dict[str, Any]]
    retrieval_time_ms: float


class RagCompareResponse(BaseModel):
    question: str
    normal_answer: str
    normal_token_usage: Optional[dict[str, int]] = None
    rag_answer: str
    rag_token_usage: Optional[dict[str, int]] = None
    sources: list[RagSource]
    cited_sources: list[RagSource]
    unsupported_citations: list[str]


class RagDebugResponse(BaseModel):
    query: str
    retrieved_documents: list[dict[str, Any]]
    context: str
    final_prompt: str
    answer: str
    sources: list[RagSource]
    cited_sources: list[RagSource]
    unsupported_citations: list[str]
    insufficient_context: bool
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    token_usage: Optional[dict[str, int]] = None


ChunkingStrategyLiteral = Literal[
    "fixed", "word", "sentence", "recursive", "markdown", "token", "semantic"
]


class DocumentUploadResponse(BaseModel):
    document_id: str
    original_filename: str
    stored_filename: str
    file_type: str
    size_bytes: int


class DocumentChunkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, examples=["D001"])
    strategy: ChunkingStrategyLiteral = "recursive"
    chunk_size: int = Field(default=500, ge=10, le=10000)
    chunk_overlap: int = Field(default=100, ge=0, le=5000)


class DocumentChunkResponse(BaseModel):
    document_id: str
    filename: str
    strategy: ChunkingStrategyLiteral
    chunk_size: int
    chunk_overlap: int
    content_hash: str
    chunk_count: int
    avg_chunk_size: float
    min_chunk_size: int
    max_chunk_size: int
    total_characters: int
    latency_ms: float
    chunks: list[dict[str, Any]]


class DocumentIndexResponse(BaseModel):
    collection: str
    document_id: str
    strategy: ChunkingStrategyLiteral
    chunk_size: int
    chunk_overlap: int
    content_hash: str
    chunks_indexed: int
    total_points_in_collection: int
    dimensions: int


class CompareChunkingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, examples=["D002"])
    strategies: Optional[list[ChunkingStrategyLiteral]] = None
    chunk_size: int = Field(default=500, ge=10, le=10000)
    chunk_overlap: int = Field(default=100, ge=0, le=5000)


class CompareChunkingResponse(BaseModel):
    document_id: str
    chunk_size: int
    chunk_overlap: int
    comparisons: list[dict[str, Any]]


class RagCompareChunkingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["What happens if I am charged twice?"])
    collections: list[str] = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class RagCompareChunkingResponse(BaseModel):
    question: str
    results: list[dict[str, Any]]


class SparseSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["duplicate payment refund"])
    top_k: int = Field(default=5, ge=1, le=30)


class BM25SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["ERR-401 login failure"])
    top_k: int = Field(default=5, ge=1, le=30)
    k1: float = Field(default=1.5, ge=0.0, le=5.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)


class SparseSearchResult(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    category: str
    section: str
    content: str
    score: float
    metric: str


class SparseSearchResponse(BaseModel):
    query: str
    metric: str
    results: list[SparseSearchResult]


class VocabularyStatsResponse(BaseModel):
    vocabulary_size: int
    document_count: int
    avg_doc_length: float
    index_build_ms: float


class TermInfoResponse(BaseModel):
    term: str
    total_term_frequency: int
    document_frequency: int
    standard_idf: float
    smoothed_idf: float
    bm25_idf: float
    posting_list: dict[str, int]


class CompareAllSearchResponse(BaseModel):
    query: str
    note: str
    keyword: dict[str, Any]
    tfidf: dict[str, Any]
    bm25: dict[str, Any]
    dense_qdrant: dict[str, Any]


FusionMethodLiteral = Literal["sparse", "dense", "weighted", "rrf", "weighted_rrf"]


class HybridSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["PAY-102 money deducted twice"])
    top_k: int = Field(default=5, ge=1, le=30)
    candidate_k: int = Field(default=20, ge=1, le=50)
    fusion_method: FusionMethodLiteral = "rrf"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=0, le=500)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    normalization: Literal["min_max", "z_score", "l2"] = "min_max"
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class HybridSearchResult(BaseModel):
    chunk_id: str
    document_id: str
    category: str
    content: str
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    dense_score: Optional[float] = None
    fusion_score: float
    final_rank: int


class HybridSearchResponse(BaseModel):
    query: str
    fusion_method: FusionMethodLiteral
    degraded: bool
    degraded_reason: Optional[str] = None
    latency_ms: float
    results: list[HybridSearchResult]


class HybridCompareResponse(BaseModel):
    query: str
    methods: dict[str, Any]


class HybridDebugResponse(HybridSearchResponse):
    sparse_candidates: list[dict[str, Any]]
    dense_candidates: list[dict[str, Any]]
    deduplicated_count: int
    alpha: float
    rrf_k: int
    normalization: str
    fusion_details: list[dict[str, Any]]


class HybridRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["PAY-102 money deducted twice. Can I get a refund?"])
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=50)
    fusion_method: FusionMethodLiteral = "rrf"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=0, le=500)
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class AdvancedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I get a refund for a duplicate payment?"])
    candidate_k: int = Field(default=20, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=30)
    rerank: bool = True
    use_mmr: bool = False
    lambda_mult: float = Field(default=0.5, ge=0.0, le=1.0)
    category: Optional[str] = None
    deduplicate: bool = True
    similarity_threshold: float = Field(default=0.96, ge=0.0, le=1.0)
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class AdvancedRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["Can I get a refund after cancelling my subscription?"])
    candidate_k: int = Field(default=20, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = True
    use_mmr: bool = True
    lambda_mult: float = Field(default=0.5, ge=0.0, le=1.0)
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


TransformStrategyLiteral = Literal[
    "original", "rewrite", "multi_query", "hyde", "step_back", "decomposition", "contextualize"
]


class QueryTransformRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["My money gone two times what to do"])
    num_queries: int = Field(default=3, ge=1, le=5)


class ContextualizeQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, examples=["session-001"])
    message: str = Field(min_length=1, examples=["Can I cancel it?"])


class TransformedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["My money was deducted twice."])
    strategy: TransformStrategyLiteral = "multi_query"
    num_queries: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=10, ge=1, le=30)
    session_id: Optional[str] = None
    rerank: bool = False
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class QueryCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["How can I cancel my subscription and get my money back?"])
    strategies: Optional[list[TransformStrategyLiteral]] = None
    num_queries: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=5, ge=1, le=20)
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class AdvancedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I get a refund for a duplicate payment?"])
    candidate_k: int = Field(default=20, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=30)
    rerank: bool = True
    use_mmr: bool = False
    lambda_mult: float = Field(default=0.5, ge=0.0, le=1.0)
    category: Optional[str] = None
    deduplicate: bool = True
    similarity_threshold: float = Field(default=0.96, ge=0.0, le=1.0)
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class AdvancedRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["Can I get a refund after cancelling my subscription?"])
    candidate_k: int = Field(default=20, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=20)
    rerank: bool = True
    use_mmr: bool = True
    lambda_mult: float = Field(default=0.5, ge=0.0, le=1.0)
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


TransformStrategyLiteral = Literal[
    "original", "rewrite", "multi_query", "hyde", "step_back", "decomposition", "contextualize"
]


class QueryTransformRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["My money gone two times what to do"])
    num_queries: int = Field(default=3, ge=1, le=5)


class ContextualizeQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, examples=["session-001"])
    message: str = Field(min_length=1, examples=["Can I cancel it?"])


class TransformedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["My money was deducted twice."])
    strategy: TransformStrategyLiteral = "multi_query"
    num_queries: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=10, ge=1, le=30)
    session_id: Optional[str] = None
    rerank: bool = False
    category: Optional[str] = None
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


class QueryCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["How can I cancel my subscription and get my money back?"])
    strategies: Optional[list[TransformStrategyLiteral]] = None
    num_queries: int = Field(default=3, ge=1, le=5)
    top_k: int = Field(default=5, ge=1, le=20)
    dense_backend: Literal["qdrant", "numpy"] = "qdrant"


IndexingStrategyLiteral = Literal[
    "flat",
    "parent_child",
    "small_to_big",
    "sentence_window",
    "contextual",
    "multi_vector",
    "hierarchical",
]


class IndexBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_reindex: bool = False
    backend: Literal["qdrant", "numpy"] = "qdrant"
    document_ids: Optional[list[str]] = None


class ParentChildIndexRequest(IndexBuildRequest):
    parent_chunk_size: int = Field(default=2000, ge=200, le=8000)
    child_chunk_size: int = Field(default=400, ge=50, le=2000)
    child_chunk_overlap: int = Field(default=50, ge=0, le=500)


class SmallToBigIndexRequest(IndexBuildRequest):
    chunk_size: int = Field(default=400, ge=50, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)


class ContextualIndexRequest(IndexBuildRequest):
    chunk_size: int = Field(default=400, ge=50, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)
    use_llm: bool = True


class MultiVectorIndexRequest(IndexBuildRequest):
    max_representations: int = Field(default=8, ge=1, le=8)
    use_llm: bool = True


class HierarchicalIndexRequest(IndexBuildRequest):
    chunk_size: int = Field(default=400, ge=50, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)
    use_llm: bool = True


class ArchitectureSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        examples=["Can I get a refund after cancelling my Pro subscription?"],
    )
    strategy: IndexingStrategyLiteral = "parent_child"
    top_k: int = Field(default=5, ge=1, le=20)
    expansion_size: int = Field(default=1, ge=0, le=5)
    window_size: int = Field(default=2, ge=0, le=5)
    representation_types: Optional[list[str]] = None
    aggregation: Literal["max", "rrf"] = "max"
    top_docs: int = Field(default=3, ge=1, le=10)
    top_sections: int = Field(default=5, ge=1, le=20)
    allow_flat_fallback: bool = True
    backend: Literal["qdrant", "numpy"] = "qdrant"


class ArchitectureCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        examples=["What are the eligibility conditions and exceptions for refunds?"],
    )
    strategies: Optional[list[IndexingStrategyLiteral]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    expansion_size: int = Field(default=1, ge=0, le=5)
    window_size: int = Field(default=2, ge=0, le=5)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class ArchitectureRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["What are the eligibility conditions and exceptions for refunds?"],
    )
    strategy: IndexingStrategyLiteral = "parent_child"
    top_k: int = Field(default=5, ge=1, le=20)
    expansion_size: int = Field(default=1, ge=0, le=5)
    window_size: int = Field(default=2, ge=0, le=5)
    representation_types: Optional[list[str]] = None
    aggregation: Literal["max", "rrf"] = "max"
    max_context_chars: int = Field(default=6000, ge=200, le=20000)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class IntelligentRouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Compare refund exceptions across subscription plans"])
    session_id: Optional[str] = None
    use_deterministic_router: bool = False


class GradeDocumentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I get a refund for a duplicate payment?"])
    documents: list[dict[str, Any]] = Field(min_length=1)


class GradeGroundingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, examples=["Refunds are eligible within 30 days [D001]."])
    documents: list[dict[str, Any]] = Field(default_factory=list)


class GradeAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["What is the refund policy and processing time?"])
    answer: str = Field(min_length=1, examples=["Refunds are eligible within 30 days."])


class AdaptiveRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["What is the refund policy?"])
    session_id: Optional[str] = None
    use_deterministic_router: bool = False
    backend: Literal["qdrant", "numpy"] = "qdrant"


class CorrectiveRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I cancel my Pro subscription and get a refund?"])
    max_retries: int = Field(default=2, ge=0, le=4)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class SelfRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["What happens when a payment fails multiple times?"])
    max_iterations: int = Field(default=3, ge=1, le=5)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class IntelligentCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I cancel my Pro subscription and get a refund?"])
    max_retries: int = Field(default=2, ge=0, le=3)
    max_iterations: int = Field(default=3, ge=1, le=4)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class LangGraphBasicRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["hello world"])


class LangGraphSupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I want my money back for a duplicate charge."])
    use_llm: bool = True


class LangGraphChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["How can CloudDesk help me?"])


class LangGraphRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["What happens if I am charged twice?"])
    top_k: int = Field(default=3, ge=1, le=20)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class LangGraphStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I want my money back for a duplicate charge."])
    graph_name: Literal["basic", "sequential", "conditional"] = "conditional"
    stream_mode: Literal["updates", "values"] = "updates"
    use_llm: bool = False


class LangGraphCyclicRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["What is the CloudDesk refund policy?"])
    max_iterations: int = Field(default=3, ge=1, le=5)
    documents: list[dict[str, Any]] = Field(default_factory=list)


class LangGraphParallelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I was charged twice and my app keeps crashing!"])
    simulated_delay_ms: float = Field(default=0.0, ge=0.0, le=500.0)


class LangGraphFanOutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I get a refund for a duplicate payment?"])
    top_k: int = Field(default=5, ge=1, le=20)
    backend: Literal["qdrant", "numpy"] = "qdrant"


class LangGraphDynamicRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["Can I cancel my subscription, receive a refund and retain account access?"])
    subquestions: Optional[list[str]] = None
    backend: Literal["qdrant", "numpy"] = "qdrant"


class LangGraphSubgraphRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subgraph_name: Literal["billing", "refund", "technical", "knowledge"] = "refund"
    message: str = Field(min_length=1, examples=["Refund status for pay_004 please"])
    customer_id: Optional[str] = None
    payment_id: Optional[str] = None


class LangGraphMapReduceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    chunk_size: int = Field(default=350, ge=50, le=4000)
    chunk_overlap: int = Field(default=40, ge=0, le=500)
    simulated_delay_ms: float = Field(default=0.0, ge=0.0, le=250.0)


class LangGraphAdvancedSupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I urgently need a refund for duplicate payment pay_004"])
    customer_id: Optional[str] = None
    payment_id: Optional[str] = None
    max_iterations: int = Field(default=2, ge=1, le=3)


class ThreadCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="New CloudDesk Support Thread", max_length=120)
    customer_id: Optional[str] = None
    thread_id: Optional[str] = None


class ThreadChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["My name is Rahul and I was charged twice."])
    customer_id: Optional[str] = None
    use_llm: bool = False


class ThreadStateUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: Optional[str] = None
    intent: Optional[str] = None
    active_issue: Optional[str] = None
    as_node: Optional[str] = None


class ThreadReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str = Field(min_length=1)


class ThreadBranchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_intent: str = Field(default="refund")
    checkpoint_id: Optional[str] = None
    as_node: str = Field(default="classify")


class CustomerMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, examples=["language"])
    value: dict[str, Any] = Field(examples=[{"preferred": "English"}])
    category: str = Field(default="preferences")


class HITLChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I was charged twice for pay_004, please refund 49."])
    thread_id: Optional[str] = None
    customer_id: Optional[str] = None
    payment_id: Optional[str] = None
    requested_tool: Optional[str] = None
    requested_args: Optional[dict[str, Any]] = None


class HITLDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(default="local-reviewer", min_length=1)
    comment: Optional[str] = None
    proposal_version: Optional[int] = None


class HITLEditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(default="local-reviewer", min_length=1)
    comment: Optional[str] = None
    edited_arguments: dict[str, Any] = Field(min_length=1)


class HITLResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    values: dict[str, Any] = Field(min_length=1, examples=[{"payment_id": "pay_004"}])


class AgenticRagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, examples=["I was charged twice. Can I get a refund?"])
    thread_id: Optional[str] = None
    customer_id: Optional[str] = None
    payment_id: Optional[str] = None
    use_llm_planner: bool = False


class AgenticPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, examples=["I was charged twice for my Pro subscription. Am I eligible for a refund?"])
    customer_id: Optional[str] = None
    payment_id: Optional[str] = None
    use_llm: bool = False


class AgentArchitectureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(
        min_length=1,
        examples=["Investigate my duplicate payment and determine refund eligibility"],
    )
    thread_id: Optional[str] = None
    customer_id: Optional[str] = None
    architecture: str = Field(default="auto")
    simulated_delay_ms: float = Field(default=0.0, ge=0.0, le=200.0)
    use_episodic_memory: bool = True
    branching_factor: int = Field(default=3, ge=1, le=4)
    max_depth: int = Field(default=2, ge=1, le=3)
    beam_width: int = Field(default=2, ge=1, le=4)


class MultiAgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["I was charged twice and cannot access my Pro subscription. Investigate both issues."],
    )
    thread_id: Optional[str] = None
    customer_id: Optional[str] = None
    architecture: str = Field(default="supervisor")


class MCPHelloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="CloudDesk", min_length=1, max_length=100, examples=["CloudDesk"])
    transport: Literal["stdio", "streamable-http"] = "stdio"


class MCPInvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, examples=["get_customer_details"])
    arguments: dict[str, Any] = Field(default_factory=dict, examples=[{"customer_id": "cust_001"}])
    transport: Literal["stdio", "streamable-http"] = "stdio"
    agent_id: Optional[str] = None


class MCPChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["Look up customer cust_001 and summarize their payment history."],
    )
    transport: Literal["stdio", "streamable-http"] = "stdio"
    agent_id: Optional[str] = None
    thread_id: Optional[str] = None


class MCPAdvancedInvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_id: Optional[str] = None
    tool_name: str = Field(min_length=1, examples=["get_payment_history"])
    arguments: dict[str, Any] = Field(default_factory=dict, examples=[{"customer_id": "cust_001"}])
    correlation_id: Optional[str] = None


class MCPAdvancedChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(
        min_length=1,
        examples=["I was charged twice last month. Investigate the payment and explain refund eligibility."],
    )
    customer_id: Optional[str] = None


class MCPAdvancedInvestigateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1, examples=["cust_001"])
    correlation_id: Optional[str] = None
    stage_delay_s: float = Field(default=0.0, ge=0.0, le=0.5)
