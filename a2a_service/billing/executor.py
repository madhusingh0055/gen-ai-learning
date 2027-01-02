"""Official A2A AgentExecutor for CloudDesk Billing Agent."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from a2a.helpers import get_data_parts, new_data_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState

from a2a_service.billing.agent import BillingAgentService, extract_ids_from_text
from a2a_service.common.logging import log_a2a_event
from a2a_service.common.persistence import SQLiteTaskRepository


class BillingAgentExecutor(AgentExecutor):
    def __init__(
        self,
        service: BillingAgentService | None = None,
        task_repo: SQLiteTaskRepository | None = None,
        *,
        step_delay_s: float = 0.0,
    ) -> None:
        self.service = service or BillingAgentService()
        self.task_repo = task_repo
        self.step_delay_s = step_delay_s
        self._cancels: dict[str, asyncio.Event] = {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        t0 = time.perf_counter()
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)
        cancel_event = asyncio.Event()
        self._cancels[task_id] = cancel_event

        user_text = context.get_user_input() or ""
        data_parts = get_data_parts(context.message.parts) if context.message else []
        structured_in: dict[str, Any] = data_parts[0] if (data_parts and isinstance(data_parts[0], dict)) else {}

        text_cid, text_pid = extract_ids_from_text(user_text)
        customer_id = structured_in.get("customer_id") or text_cid
        payment_id = structured_in.get("payment_id") or text_pid
        step_delay = float(structured_in.get("step_delay_s", self.step_delay_s))

        # Check explicit trusted caller principal if present on metadata
        corr_id = str(structured_in.get("correlation_id") or context_id)

        try:
            if not context.current_task and context.message is not None:
                task = new_task_from_user_message(context.message)
                task.id = task_id
                task.context_id = context_id
                await event_queue.enqueue_event(task)
            if self.task_repo:
                self.task_repo.upsert(
                    task_id=task_id, context_id=context_id, agent_id="billing",
                    status="submitted", input_ref=user_text[:200],
                )

            if not customer_id and ("payment" in user_text.lower() or not user_text.strip()):
                msg = updater.new_agent_message(
                    [new_text_part("To investigate your payment, please share your customer ID (e.g. cust_001) and optionally the payment ID (e.g. pay_004).")]
                )
                await updater.requires_input(message=msg)
                if self.task_repo:
                    self.task_repo.upsert(
                        task_id=task_id, context_id=context_id, agent_id="billing",
                        status="input_required", input_ref=user_text[:200],
                    )
                log_a2a_event(
                    correlation_id=corr_id, task_id=task_id, context_id=context_id,
                    source_agent="external", destination_agent="billing",
                    status="input_required", duration_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return

            await updater.start_work(
                message=updater.new_agent_message([new_text_part(f"Investigating payments for {customer_id}...")])
            )
            if self.task_repo:
                self.task_repo.upsert(
                    task_id=task_id, context_id=context_id, agent_id="billing",
                    status="working", input_ref=user_text[:200],
                )

            artifact = await self.service.investigate(
                customer_id=customer_id,
                payment_id=payment_id,
                user_text=user_text,
                step_delay_s=min(max(step_delay, 0.0), 1.0),
                cancel_event=cancel_event,
            )

            art_dict = artifact.model_dump(mode="json")
            await updater.add_artifact(
                parts=[new_data_part(art_dict), new_text_part(artifact.note)],
                name="billing_investigation",
            )

            if cancel_event.is_set() or artifact.status == "partial":
                await updater.cancel(
                    message=updater.new_agent_message([new_text_part("Billing investigation cancelled (read-only).")])
                )
                final_status = "canceled"
            elif artifact.status == "error":
                await updater.failed(
                    message=updater.new_agent_message([new_text_part(artifact.note)])
                )
                final_status = "failed"
            else:
                await updater.complete(
                    message=updater.new_agent_message([new_text_part(artifact.note)])
                )
                final_status = "completed"

            if self.task_repo:
                self.task_repo.upsert(
                    task_id=task_id, context_id=context_id, agent_id="billing",
                    status=final_status, input_ref=user_text[:200], artifacts=[art_dict],
                    error_info=artifact.note if final_status == "failed" else None,
                )
            log_a2a_event(
                correlation_id=corr_id, task_id=task_id, context_id=context_id,
                source_agent="external", destination_agent="billing",
                status=final_status, duration_ms=(time.perf_counter() - t0) * 1000.0,
                mcp_tool_calls=1,
            )
        finally:
            self._cancels.pop(task_id, None)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or ""
        context_id = context.context_id or uuid.uuid4().hex
        ev = self._cancels.get(task_id)
        if ev is not None:
            ev.set()
        updater = TaskUpdater(event_queue, task_id or uuid.uuid4().hex, context_id)
        await updater.cancel(
            message=updater.new_agent_message([new_text_part("Cancellation acknowledged for read-only billing investigation.")])
        )
        if self.task_repo and task_id:
            self.task_repo.upsert(
                task_id=task_id, context_id=context_id, agent_id="billing",
                status="canceled",
            )
