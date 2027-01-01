"""Advanced document indexing and retrieval architectures package."""

from rag_service.advanced_indexing.contextual_retrieval import contextual_search, index_contextual
from rag_service.advanced_indexing.evaluator import evaluate_architecture_results
from rag_service.advanced_indexing.hierarchical import (
    explain_raptor,
    hierarchical_search,
    index_hierarchical,
)
from rag_service.advanced_indexing.multi_vector import index_multi_vector, multi_vector_search
from rag_service.advanced_indexing.parent_child import index_parent_child, parent_child_search
from rag_service.advanced_indexing.retriever import (
    SUPPORTED_STRATEGIES,
    AdvancedIndexingRetriever,
    compare_architectures,
)
from rag_service.advanced_indexing.sentence_window import index_sentence_window, sentence_window_search
from rag_service.advanced_indexing.small_to_big import (
    flat_chunk_search,
    index_small_to_big,
    small_to_big_search,
)

__all__ = [
    "SUPPORTED_STRATEGIES",
    "AdvancedIndexingRetriever",
    "compare_architectures",
    "contextual_search",
    "evaluate_architecture_results",
    "explain_raptor",
    "flat_chunk_search",
    "hierarchical_search",
    "index_contextual",
    "index_hierarchical",
    "index_multi_vector",
    "index_parent_child",
    "index_sentence_window",
    "index_small_to_big",
    "multi_vector_search",
    "parent_child_search",
    "sentence_window_search",
    "small_to_big_search",
]
