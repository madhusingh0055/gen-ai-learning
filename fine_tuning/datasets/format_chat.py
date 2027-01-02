"""Format SupportExample records into chat-completion JSONL training pairs."""

from __future__ import annotations

import json
from typing import Any

from fine_tuning.config import SYSTEM_CLASSIFIER_PROMPT
from fine_tuning.schemas import SupportExample


def format_chat_example(example: SupportExample) -> dict[str, Any]:
    target = json.dumps(
        {
            "category": example.category,
            "priority": example.priority,
            "requires_human": example.requires_human,
        },
        separators=(",", ":"),
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_CLASSIFIER_PROMPT},
            {"role": "user", "content": example.text},
            {"role": "assistant", "content": target},
        ]
    }
