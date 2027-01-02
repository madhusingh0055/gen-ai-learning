"""Combined conversation memory manager (sliding window + incremental summary)."""

from __future__ import annotations

from typing import Any

from context_engineering.schemas import StructuredConversationSummary
from context_engineering.sliding_window import trim_by_token_budget, trim_last_n_messages
from context_engineering.summarization import summarize_conversation


class ConversationMemoryManager:
    def __init__(self, *, max_recent_messages: int = 6, max_tokens: int = 2000) -> None:
        self.max_recent_messages = max_recent_messages
        self.max_tokens = max_tokens
        self._history: dict[str, list[dict[str, Any]]] = {}
        self._summaries: dict[str, StructuredConversationSummary] = {}

    def append(self, session_id: str, message: dict[str, Any]) -> None:
        self._history.setdefault(session_id, []).append(message)

    def get_window(self, session_id: str, *, customer_id: str | None = None) -> dict[str, Any]:
        msgs = self._history.get(session_id, [])
        recent = trim_last_n_messages(msgs, self.max_recent_messages)
        recent = trim_by_token_budget(recent, self.max_tokens)
        older_count = max(0, len(msgs) - len(recent))
        if older_count > 0:
            summary = summarize_conversation(
                msgs[:older_count],
                previous_summary=self._summaries.get(session_id),
                customer_id=customer_id,
            )
            self._summaries[session_id] = summary
        return {
            "session_id": session_id,
            "summary": self._summaries.get(session_id),
            "recent_messages": recent,
            "total_messages": len(msgs),
        }
