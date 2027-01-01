"""LangGraph state schema examples: TypedDict, Pydantic, dataclass, Annotated, MessagesState.

Key concepts for learning:
- Shared workflow state:
  - State is the single typed container passed through every node in a graph.
- Partial state updates:
  - A node should NOT mutate `state` in place. Instead, it returns a dict of
    only the keys it wants to update (e.g. `return {"intent": "refund"}`).
- Required vs. optional fields & Input/Output schemas:
  - You can define slim input/output schemas so callers only pass `message`
    while internal nodes share richer scratch fields.
- Default replacement vs. Annotated reducers:
  - Plain fields (`intent: str`) replace the old value on update.
  - Annotated fields (`execution_trace: Annotated[list[str], add]`) accumulate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


class BasicState(TypedDict):
    """Minimal state for the non-LLM hello-world LangGraph."""

    message: str


class SupportInputState(TypedDict):
    """Example slim input schema accepted from an API caller."""

    message: str


class SupportOutputState(TypedDict):
    """Example slim output schema returned to an API caller."""

    response: str
    intent: str
    execution_trace: Annotated[list[str], add]


class SupportState(TypedDict, total=False):
    """Primary shared state for sequential and conditional support graphs."""

    message: str
    intent: str
    customer_id: str | None
    customer_details: dict[str, Any] | None
    documents: list[dict[str, Any]]
    response: str
    selected_node: str
    validation_ok: bool
    iteration: int
    status: str
    execution_trace: Annotated[list[str], add]
    node_latencies_ms: Annotated[dict[str, float], lambda a, b: {**a, **b}]
    token_usage: dict[str, int] | None
    errors: Annotated[list[str], add]


class RAGGraphState(TypedDict, total=False):
    """Shared state for the sequential LangGraph conversion of Basic RAG."""

    query: str
    top_k: int
    backend: str
    documents: list[dict[str, Any]]
    context: str
    included_documents: list[dict[str, Any]]
    answer: str
    citations: list[str]
    validation: dict[str, Any]
    token_usage: dict[str, int] | None
    execution_trace: Annotated[list[str], add]
    node_latencies_ms: Annotated[dict[str, float], lambda a, b: {**a, **b}]
    status: str


class PydanticSupportState(BaseModel):
    """Alternative state schema using Pydantic for strict runtime validation."""

    message: str
    intent: str = "unknown"
    response: str = ""
    execution_trace: Annotated[list[str], add] = Field(default_factory=list)


@dataclass
class DataclassSupportState:
    """Alternative state schema using Python's built-in dataclass."""

    message: str
    intent: str = "unknown"
    response: str = ""
    execution_trace: Annotated[list[str], add] = field(default_factory=list)


class ChatState(MessagesState):
    """Conversational state inheriting `messages: Annotated[list[AnyMessage], add_messages]`."""

    pass
