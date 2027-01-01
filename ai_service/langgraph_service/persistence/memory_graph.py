"""InMemorySaver conversational graph + short-term message trimming utilities.

Key concepts for learning:
- Thread-scoped short-term memory:
  - Passing `config={"configurable": {"thread_id": "customer-001"}}` lets
    LangGraph load & save message history per thread automatically.
- Message trimming:
  - Prevents context windows from growing unboundedly while preserving valid
    message ordering and keeping tool-call/tool-result pairs intact.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from langchain_service.model import get_chat_model


def approx_token_counter(messages: list[BaseMessage]) -> int:
    """Simple character-based token estimate (~4 chars/token) for trimming demos."""
    return sum(max(1, len(str(m.content)) // 4) for m in messages)


def trim_conversation_window(
    messages: list[BaseMessage],
    *,
    max_tokens: int = 300,
    include_system: bool = True,
) -> list[BaseMessage]:
    """Trim messages to fit `max_tokens` while keeping recent context & valid start."""
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",
        token_counter=approx_token_counter,
        include_system=include_system,
        start_on="human",
        allow_partial=False,
    )


def summarize_older_messages(messages: list[BaseMessage], *, keep_last: int = 4) -> dict[str, Any]:
    """Return a concise summary of older messages plus the recent message window."""
    if len(messages) <= keep_last:
        return {"summary": "", "recent_messages": messages, "trimmed_count": 0}
    older = messages[:-keep_last]
    recent = messages[-keep_last:]
    lines = [f"{m.type}: {str(m.content)[:80]}" for m in older]
    return {
        "summary": "Earlier conversation summary: " + " | ".join(lines),
        "recent_messages": recent,
        "trimmed_count": len(older),
    }


def build_in_memory_chat_graph(*, checkpointer: InMemorySaver | None = None, model: Any = None):
    """Compile a MessagesState graph backed by InMemorySaver."""

    def chatbot(state: MessagesState) -> dict[str, list[Any]]:
        trimmed = trim_conversation_window(state["messages"], max_tokens=600)
        if model is not None:
            reply = model.invoke(trimmed)
        else:
            llm = get_chat_model(temperature=0.3, max_tokens=256)
            reply = llm.invoke(trimmed)
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    saver = checkpointer or InMemorySaver()
    return builder.compile(checkpointer=saver), saver


def demo_in_memory_continuity() -> dict[str, Any]:
    """Deterministic demo showing same-thread memory & cross-thread isolation."""

    class _EchoMemoryModel:
        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            text_all = " ".join(str(m.content) for m in messages)
            if "what is my name" in str(messages[-1].content).lower():
                if "rahul" in text_all.lower():
                    return AIMessage(content="Your name is Rahul.")
                return AIMessage(content="I do not know your name yet.")
            return AIMessage(content="Nice to meet you!")

    graph, _ = build_in_memory_chat_graph(model=_EchoMemoryModel())
    cfg_1 = {"configurable": {"thread_id": "customer-001"}}
    cfg_2 = {"configurable": {"thread_id": "customer-002"}}
    graph.invoke({"messages": [HumanMessage(content="My name is Rahul")]}, config=cfg_1)
    same_thread = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, config=cfg_1)
    other_thread = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, config=cfg_2)
    return {
        "thread_1_reply": same_thread["messages"][-1].content,
        "thread_2_reply": other_thread["messages"][-1].content,
    }
