"""Sliding-window memory preserving tool-call / tool-result message integrity.

Message count vs. token-based trimming:
- Message-count trimming (`last_n_messages`) is simple but blind to huge JSON tool outputs.
- Turn-based trimming (`last_n_turns`) groups user→assistant exchanges cleanly.
- Token-budget trimming caps actual token usage while keeping paired tool calls & ToolMessages together.
"""

from __future__ import annotations

from typing import Any

from context_engineering.tokenizer import count_tokens


def _has_tool_calls(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "assistant" and bool(msg.get("tool_calls"))


def _is_tool_msg(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "tool"


def _group_atomic_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Keep assistant(tool_calls) paired with all following matching tool messages."""
    units: list[list[dict[str, Any]]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if _has_tool_calls(msg):
            expected_ids = {
                str(tc.get("id")) for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict) and tc.get("id")
            }
            group = [msg]
            j = i + 1
            while j < len(messages) and _is_tool_msg(messages[j]):
                tc_id = str(messages[j].get("tool_call_id", ""))
                if not expected_ids or tc_id in expected_ids:
                    group.append(messages[j])
                    j += 1
                else:
                    break
            units.append(group)
            i = j
        elif _is_tool_msg(msg):
            # Drop orphaned ToolMessage with no preceding assistant tool_call!
            i += 1
        else:
            units.append([msg])
            i += 1
    return units


def trim_last_n_messages(messages: list[dict[str, Any]], max_messages: int) -> list[dict[str, Any]]:
    if max_messages <= 0:
        return []
    units = _group_atomic_units(messages)
    kept: list[dict[str, Any]] = []
    for unit in reversed(units):
        if len(kept) + len(unit) <= max_messages:
            kept = unit + kept
        else:
            break
    return kept


def trim_last_n_turns(messages: list[dict[str, Any]], max_turns: int) -> list[dict[str, Any]]:
    if max_turns <= 0:
        return []
    units = _group_atomic_units(messages)
    kept_units: list[list[dict[str, Any]]] = []
    turns = 0
    for unit in reversed(units):
        kept_units.insert(0, unit)
        if unit[0].get("role") == "user":
            turns += 1
            if turns >= max_turns:
                break
    return [m for u in kept_units for m in u]


def trim_by_token_budget(messages: list[dict[str, Any]], max_tokens: int) -> list[dict[str, Any]]:
    if max_tokens <= 0:
        return []
    units = _group_atomic_units(messages)
    kept: list[dict[str, Any]] = []
    used = 0
    for unit in reversed(units):
        unit_tokens = sum(count_tokens(m).tokens for m in unit)
        if used + unit_tokens <= max_tokens:
            kept = unit + kept
            used += unit_tokens
        else:
            break
    return kept
