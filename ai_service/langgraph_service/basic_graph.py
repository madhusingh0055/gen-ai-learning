"""First non-LLM LangGraph workflow + MessagesState chatbot graph.

Line-by-line walkthrough of our first graph:
- `StateGraph(BasicState)`: creates a graph builder bound to our state schema.
- `add_node("process", process_message)`: registers a Python function as a node.
- `add_edge(START, "process")`: wires the graph entry point to `process`.
- `add_edge("process", END)`: terminates the graph after `process`.
- `compile()`: validates edges/schema and produces an executable runnable graph.
- `invoke({"message": "hello world"})`: runs the graph and returns final state.

Note on MessagesState:
- `MessagesState` ships with `messages: Annotated[list[AnyMessage], add_messages]`.
- Conversation history lives inside graph state for ONE invocation; persistent
  memory across separate HTTP requests requires external state or checkpointing
  (intentionally deferred to a later session).
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from langchain_service.model import get_chat_model
from langgraph_service.nodes import SUPPORT_SYSTEM_PROMPT
from langgraph_service.state import BasicState, ChatState


def process_message(state: BasicState) -> dict[str, str]:
    """Deterministic node: transform text to uppercase without mutating input state."""
    clean = state["message"].strip()
    if not clean:
        raise ValueError("message cannot be empty.")
    return {"message": clean.upper()}


def build_basic_graph():
    """Compile the minimal non-LLM graph: START -> process -> END."""
    builder = StateGraph(BasicState)
    builder.add_node("process", process_message)
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    return builder.compile()


def run_basic_graph(message: str) -> dict[str, Any]:
    """Execute the basic non-LLM LangGraph and return observable metadata."""
    start = time.perf_counter()
    graph = build_basic_graph()
    result = graph.invoke({"message": message})
    return {
        "input_message": message,
        "output_message": result["message"],
        "nodes_executed": ["process"],
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        "status": "completed",
    }


def build_chat_graph(*, model: Any = None):
    """Compile a MessagesState chatbot graph using ChatNVIDIA (or injected mock model)."""

    def chatbot(state: MessagesState) -> dict[str, list[Any]]:
        llm = model or get_chat_model(temperature=0.3, max_tokens=512)
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(ChatState)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile()


def run_chat_graph(message: str, *, history: list[Any] | None = None, model: Any = None) -> dict[str, Any]:
    """Invoke the MessagesState chatbot graph for a single request."""
    clean = message.strip()
    if not clean:
        raise ValueError("message cannot be empty.")

    start = time.perf_counter()
    messages = [SystemMessage(content=SUPPORT_SYSTEM_PROMPT)]
    if history:
        messages.extend(history)
    messages.append(HumanMessage(content=clean))

    graph = build_chat_graph(model=model)
    result = graph.invoke({"messages": messages})
    last = result["messages"][-1]
    usage = None
    meta = getattr(last, "usage_metadata", None)
    if isinstance(meta, dict):
        usage = {
            "prompt_tokens": int(meta.get("input_tokens", 0)),
            "completion_tokens": int(meta.get("output_tokens", 0)),
            "total_tokens": int(meta.get("total_tokens", 0)),
        }
    return {
        "response": str(last.content),
        "message_count": len(result["messages"]),
        "messages": [
            {"id": getattr(m, "id", None), "type": getattr(m, "type", "unknown"), "content": str(m.content)}
            for m in result["messages"]
        ],
        "nodes_executed": ["chatbot"],
        "token_usage": usage,
        "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
        "status": "completed",
        "persistence_note": "In-graph MessagesState is scoped to one invocation; checkpointing is not enabled yet.",
    }
