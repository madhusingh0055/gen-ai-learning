"""Persistent CloudDesk customer support graph compiled with checkpointer + Store.

Key concepts for learning:
- Selective turn reset:
  - When a new user message arrives on an existing thread, we reset
    request-specific scratch fields (`retrieved_documents`, `tool_results`,
    `response`, `iteration`) while preserving `messages`, `customer_id`, and
    `active_issue`.
- Lightweight refs:
  - Store short document IDs/snippets in checkpoints rather than multi-MB bodies.
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, MessagesState, START, StateGraph
from langgraph.store.base import BaseStore

from langchain_service.model import get_chat_model
from langgraph_service.nodes import SPECIALIZED_TEMPLATES, _heuristic_intent
from langgraph_service.persistence.checkpointer import get_sqlite_checkpointer
from langgraph_service.persistence.memory_store import customer_namespace, get_memory_store
from langgraph_service.persistence.thread_manager import (
    acquire_thread_lock,
    touch_thread,
    validate_thread_id,
)

_CUST_RE = re.compile(r"\b(cust_\d+|c\d{3})\b", re.IGNORECASE)
_NAME_RE = re.compile(r"\bmy name is ([A-Za-z]+)\b", re.IGNORECASE)

_cached_persistent_graph: Any = None
_cached_checkpointer_id: int | None = None


class PersistentSupportState(MessagesState):
    """Persistent state combining conversation messages + support workflow context."""

    customer_id: str | None
    intent: str | None
    active_issue: str | None
    retrieved_documents: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    response: str | None
    iteration: int


def build_persistent_support_graph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    use_llm: bool = False,
):
    """Compile PersistentSupportState graph with checkpointer AND long-term Store."""

    def classify_and_context(state: PersistentSupportState) -> dict[str, Any]:
        last_human = next((m for m in reversed(state["messages"]) if getattr(m, "type", "") == "human"), None)
        text = str(last_human.content) if last_human else ""
        intent = _heuristic_intent(text)
        m_cust = _CUST_RE.search(text)
        customer_id = m_cust.group(1) if m_cust else state.get("customer_id")
        active_issue = "duplicate_payment" if "twice" in text.lower() or "duplicate" in text.lower() else (
            intent if intent not in ("general", "unknown") else state.get("active_issue")
        )
        return {
            "customer_id": customer_id,
            "intent": intent,
            "active_issue": active_issue,
            "iteration": int(state.get("iteration", 0)) + 1,
        }

    def retrieve_refs(state: PersistentSupportState) -> dict[str, Any]:
        intent = state.get("intent") or "general"
        if intent == "refund":
            refs = [{"document_id": "D001", "title": "Refund Policy"}]
        elif intent == "billing":
            refs = [{"document_id": "D004", "title": "Billing Policy"}]
        elif intent == "technical":
            refs = [{"document_id": "D003", "title": "Troubleshooting Guide"}]
        elif intent == "account":
            refs = [{"document_id": "D005", "title": "Account Policy"}]
        else:
            refs = []
        return {"retrieved_documents": refs}

    def generate_reply(state: PersistentSupportState, *, store: BaseStore) -> dict[str, Any]:
        intent = state.get("intent") or "general"
        cid = state.get("customer_id")
        memory_note = ""
        memory_events: list[dict[str, Any]] = []
        if store is not None and cid:
            items = store.search(customer_namespace(cid, "preferences"))
            if items:
                prefs = {it.key: it.value for it in items}
                memory_note = f" [Loaded preferences for {cid}: {', '.join(sorted(prefs.keys()))}]"
                memory_events.append({"event": "store_search", "customer_id": cid, "keys": sorted(prefs.keys())})

        last_human = next((m for m in reversed(state["messages"]) if getattr(m, "type", "") == "human"), None)
        last_text = str(last_human.content) if last_human else ""
        if use_llm:
            llm = get_chat_model(temperature=0.3, max_tokens=256)
            msg = llm.invoke(state["messages"])
            reply_text = str(msg.content).strip()
        elif "what is my name" in last_text.lower():
            found = None
            for m in reversed(state["messages"]):
                nm = _NAME_RE.search(str(m.content))
                if nm:
                    found = nm.group(1)
                    break
            reply_text = f"Your name is {found}." if found else "I do not have your name recorded in this thread yet."
        else:
            key = f"{intent}_support" if f"{intent}_support" in SPECIALIZED_TEMPLATES else "general_support"
            refs = state.get("retrieved_documents") or []
            cite = f" (Ref: [{refs[0]['document_id']}])" if refs else ""
            reply_text = f"{SPECIALIZED_TEMPLATES[key]}{cite}{memory_note}"

        return {
            "response": reply_text,
            "tool_results": memory_events,
            "messages": [AIMessage(content=reply_text)],
        }

    b = StateGraph(PersistentSupportState)
    b.add_node("classify", classify_and_context)
    b.add_node("retrieve", retrieve_refs)
    b.add_node("generate", generate_reply)
    b.add_edge(START, "classify")
    b.add_edge("classify", "retrieve")
    b.add_edge("retrieve", "generate")
    b.add_edge("generate", END)

    cp = checkpointer if checkpointer is not None else get_sqlite_checkpointer()
    st = store if store is not None else get_memory_store()
    return b.compile(checkpointer=cp, store=st)


def get_app_persistent_graph(*, use_llm: bool = False):
    """Compile and reuse the singleton persistent graph tied to app SQLite lifecycle."""
    global _cached_persistent_graph, _cached_checkpointer_id
    cp = get_sqlite_checkpointer()
    if _cached_persistent_graph is None or _cached_checkpointer_id != id(cp):
        _cached_persistent_graph = build_persistent_support_graph(
            checkpointer=cp,
            store=get_memory_store(),
            use_llm=use_llm,
        )
        _cached_checkpointer_id = id(cp)
    return _cached_persistent_graph


def reset_cached_persistent_graph() -> None:
    global _cached_persistent_graph, _cached_checkpointer_id
    _cached_persistent_graph = None
    _cached_checkpointer_id = None


def run_persistent_chat(
    thread_id: str,
    message: str,
    *,
    customer_id: str | None = None,
    graph: Any = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Send one turn on a persistent thread with serialized per-thread locking."""
    tid = validate_thread_id(thread_id)
    clean_msg = message.strip()
    if not clean_msg:
        raise ValueError("message cannot be empty.")

    t0 = time.perf_counter()
    with acquire_thread_lock(tid):
        touch_thread(tid, customer_id=customer_id)
        target = graph or get_app_persistent_graph(use_llm=use_llm)
        config = {"configurable": {"thread_id": tid}}
        # Reset ONLY request-specific fields; preserve messages/customer_id/active_issue!
        payload: dict[str, Any] = {
            "messages": [HumanMessage(content=clean_msg)],
            "retrieved_documents": [],
            "tool_results": [],
            "response": None,
            "iteration": 0,
        }
        if customer_id is not None:
            payload["customer_id"] = customer_id

        out = target.invoke(payload, config=config)
        snap = target.get_state(config)
        cp_cfg = snap.config.get("configurable", {})
        parent_cfg = (snap.parent_config or {}).get("configurable", {})

    return {
        "thread_id": tid,
        "checkpoint_id": cp_cfg.get("checkpoint_id"),
        "parent_checkpoint_id": parent_cfg.get("checkpoint_id"),
        "response": out.get("response", ""),
        "customer_id": out.get("customer_id"),
        "intent": out.get("intent"),
        "active_issue": out.get("active_issue"),
        "retrieved_documents": out.get("retrieved_documents", []),
        "memory_events": out.get("tool_results", []),
        "message_count": len(out.get("messages", [])),
        "next_nodes": list(snap.next or ()),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "status": "completed",
    }
