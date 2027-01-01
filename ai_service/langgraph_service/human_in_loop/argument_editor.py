"""Human argument editing with strict schema validation and approval invalidation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph_service.human_in_loop.approval_manager import get_approval, supersede_with_edit
from langgraph_service.human_in_loop.audit import record_audit_event
from langgraph_service.human_in_loop.write_tools import validate_tool_arguments


def apply_argument_edit(
    action_id: str,
    edited_arguments: dict[str, Any],
    *,
    reviewer_id: str = "local-reviewer",
    comment: str | None = None,
    approvals_path: Path | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    """Validate edited arguments, bump proposal version, and invalidate prior approval."""
    current = get_approval(action_id, path=approvals_path)
    if current is None:
        raise ValueError(f"Approval '{action_id}' not found.")

    merged_args = {**current["arguments"], **edited_arguments}
    validated = validate_tool_arguments(current["tool_name"], merged_args)

    updated = supersede_with_edit(
        action_id,
        new_arguments=validated,
        reviewer_id=reviewer_id,
        comment=comment,
        path=approvals_path,
    )
    record_audit_event(
        thread_id=updated["thread_id"],
        action_id=action_id,
        proposal_version=updated["proposal_version"],
        event_type="arguments_modified",
        result_status="pending_reapproval",
        reviewer_id=reviewer_id,
        details={"old_hash": current["argument_hash"], "new_hash": updated["argument_hash"]},
        log_path=audit_path,
    )
    return updated
