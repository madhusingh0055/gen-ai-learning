"""Official A2A AgentExecutor for CloudDesk Refund Agent."""

from __future__ import annotations

import time
import uuid
from typing import Any

from a2a.helpers import get_data_parts, new_data_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState

from a2a_service.billing.agent import extract_ids_from_text
from a2a_service.common.logging import log_a2a_event
from a2a_service.common.persistence import SQLiteTaskRepository
from a2a_service.refund.agent import RefundAgentService


class RefundAgentExecutor(AgentExecutor):
    def __init__(
        self,
        service: RefundAgentService | None = None,
        task_repo: SQLiteTaskRepository | None = None,
    ) -> None:
        self.service = service or RefundAgentService()
        self.task_repo = task_repo

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        t0 = time.perf_counter()
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)

        user_text = context.get_user_input() or ""
        data_parts = get_data_parts(context.message.parts) if context.message else []
        structured_in: dict[str, Any] = data_parts[0] if (data_parts and isinstance(data_parts[0], dict)) else {}

        text_cid, _ = extract_ids_from_text(user_text)
        customer_id = structured_in.get("customer_id") or text_cid
        duplicate_detected = bool(structured_in.get("duplicate_detected", False))
        payment_ids = list(structured_in.get("payment_ids", []))
        corr_id = str(structured_in.get("correlation_id") or context_id)

        if not context.current_task and context.message is not None:
            task = new_task_from_user_message(context.message)
            task.id = task_id
            task.context_id = context_id
            await event_queue.enqueue_event(task)
        if not customer_id:
            await updater.requires_input(
                message=updater.new_agent_message([new_text_part("Please provide a customer ID to evaluate refund eligibility.")])
            )
            return

        await updater.start_work(
            message=updater.new_agent_message([new_text_part(f"Evaluating refund eligibility for {customer_id}...")])
        )
        artifact = await self.service.evaluate(
            customer_id=customer_id,
            duplicate_detected=duplicate_detected,
            payment_ids=payment_ids,
        )
        art_dict = artifact.model_dump(mode="json")
        await updater.add_artifact(
            parts=[new_data_part(art_dict), new_text_part(artifact.note)],
            name="refund_evaluation",
        )
        await updater.complete(message=updater.new_agent_message([new_text_part(artifact.note)]))

        if self.task_repo:
            self.task_repo.upsert(
                task_id=task_id, context_id=context_id, agent_id="refund",
                status="completed", input_ref=user_text[:200], artifacts=[art_dict],
            )
        log_a2a_event(
            correlation_id=corr_id, task_id=task_id, context_id=context_id,
            source_agent="external", destination_agent="refund",
            status="completed", duration_ms=(time.perf_counter() - t0) * 1000.0,
            mcp_tool_calls=2,
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id or uuid.uuid4().hex, context.context_id or uuid.uuid4().hex)
        await updater.cancel(
            message=updater.new_agent_message([new_text_part("Refund evaluation task cancelled.")])
        )
