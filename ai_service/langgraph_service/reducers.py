"""State reducers demonstrating replacement vs. accumulation vs. custom merges.

Key concepts for learning:
- Without a reducer:
  - Updating `results` overwrites the previous list.
  - If two parallel nodes write to `results` in the SAME step, LangGraph raises
    `InvalidUpdateError` because it does not know which value wins!
- With a reducer (`Annotated[Type, merge_fn]`):
  - LangGraph calls `merge_fn(existing_value, new_value)` to combine updates
    deterministically — sequentially AND across parallel branches.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


def add_counts(existing: int, update: int) -> int:
    """Counter reducer: accumulates integer deltas."""
    return (existing or 0) + (update or 0)


def merge_dicts(existing: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Custom dictionary reducer: shallow-merges keys (newer value wins)."""
    return {**(existing or {}), **(update or {})}


def add_unique(existing: list[str], update: list[str]) -> list[str]:
    """Duplicate-aware list reducer: appends only unseen items in order."""
    result = list(existing or [])
    for item in update or []:
        if item not in result:
            result.append(item)
    return result


class ReplaceState(TypedDict):
    results: list[str]


class AccumulateState(TypedDict):
    results: Annotated[list[str], add]
    counter: Annotated[int, add_counts]
    metadata: Annotated[dict[str, Any], merge_dicts]
    tags: Annotated[list[str], add_unique]


class MessageAccumState(TypedDict):
    messages: Annotated[list[Any], add_messages]


def demo_replacement_vs_reducer() -> dict[str, Any]:
    """Compare sequential overwrite (no reducer) vs. accumulation (with reducers)."""
    # 1. No reducer: second node replaces first node's list.
    b_rep = StateGraph(ReplaceState)
    b_rep.add_node("a", lambda s: {"results": ["from_a"]})
    b_rep.add_node("b", lambda s: {"results": ["from_b"]})
    b_rep.add_edge(START, "a")
    b_rep.add_edge("a", "b")
    b_rep.add_edge("b", END)
    rep_out = b_rep.compile().invoke({"results": []})

    # 2. With reducers: list, counter, dict, and unique tags all combine cleanly.
    b_acc = StateGraph(AccumulateState)
    b_acc.add_node(
        "a",
        lambda s: {
            "results": ["from_a"],
            "counter": 1,
            "metadata": {"step_a": True},
            "tags": ["billing", "urgent"],
        },
    )
    b_acc.add_node(
        "b",
        lambda s: {
            "results": ["from_b"],
            "counter": 2,
            "metadata": {"step_b": True},
            "tags": ["urgent", "refund"],
        },
    )
    b_acc.add_edge(START, "a")
    b_acc.add_edge("a", "b")
    b_acc.add_edge("b", END)
    acc_out = b_acc.compile().invoke({"results": [], "counter": 0, "metadata": {}, "tags": []})
    return {"without_reducer": rep_out, "with_reducers": acc_out}


def demo_parallel_conflict_without_reducer() -> str:
    """Show why parallel nodes writing to one plain field raise an error."""
    b = StateGraph(ReplaceState)
    b.add_node("left", lambda s: {"results": ["left"]})
    b.add_node("right", lambda s: {"results": ["right"]})
    b.add_edge(START, "left")
    b.add_edge(START, "right")
    b.add_edge("left", END)
    b.add_edge("right", END)
    try:
        b.compile().invoke({"results": []})
        return "unexpected_success"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def demo_add_messages_reducer() -> dict[str, Any]:
    """Demonstrate add_messages appending new messages and replacing matching IDs."""
    b = StateGraph(MessageAccumState)
    b.add_node(
        "reply",
        lambda s: {
            "messages": [
                HumanMessage(id="msg-1", content="Updated question with same ID"),
                AIMessage(id="msg-2", content="Hello from assistant!"),
            ]
        },
    )
    b.add_edge(START, "reply")
    b.add_edge("reply", END)
    out = b.compile().invoke(
        {"messages": [HumanMessage(id="msg-1", content="Original question")]}
    )
    return {
        "count": len(out["messages"]),
        "messages": [{"id": m.id, "type": m.type, "content": m.content} for m in out["messages"]],
    }
