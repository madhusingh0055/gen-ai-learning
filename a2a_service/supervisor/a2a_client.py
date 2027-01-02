"""Official A2A v1.0 client wrapper with auth headers, allowlisting, timeouts & streaming."""

from __future__ import annotations

import uuid
from typing import Any, AsyncIterator

import httpx
from a2a.client.client_factory import ClientConfig, create_client
from a2a.helpers import get_data_parts, get_message_text, new_data_part, new_text_part
from a2a.types import (
    CancelTaskRequest,
    GetTaskRequest,
    Message,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskState,
)

from a2a_service.common.config import A2A_TIMEOUT_SECONDS
from a2a_service.common.security import assert_allowlisted_url

_STATE_NAMES = {v: k.replace("TASK_STATE_", "").lower() for k, v in TaskState.items()}


def state_name(state_val: int) -> str:
    return _STATE_NAMES.get(state_val, "unknown")


def extract_task_summary(task: Task) -> dict[str, Any]:
    artifacts_out: list[dict[str, Any]] = []
    for art in task.artifacts:
        data_parts = get_data_parts(art.parts)
        text_parts = [p.text for p in art.parts if p.HasField("text")]
        artifacts_out.append(
            {
                "name": art.name,
                "artifact_id": art.artifact_id,
                "data": data_parts[0] if data_parts else None,
                "text": " ".join(text_parts).strip(),
            }
        )
    status_msg = ""
    if task.status.HasField("message"):
        status_msg = get_message_text(task.status.message)
    return {
        "task_id": task.id,
        "context_id": task.context_id,
        "status": state_name(task.status.state),
        "status_message": status_msg,
        "artifacts": artifacts_out,
    }


def _build_user_message(
    text: str,
    *,
    data: dict[str, Any] | None = None,
    context_id: str | None = None,
    task_id: str | None = None,
) -> Message:
    parts = [new_text_part(text)]
    if data:
        parts.append(new_data_part(data))
    kwargs: dict[str, Any] = {
        "message_id": uuid.uuid4().hex,
        "role": Role.ROLE_USER,
        "parts": parts,
    }
    if context_id:
        kwargs["context_id"] = context_id
    if task_id:
        kwargs["task_id"] = task_id
    return Message(**kwargs)


class CloudDeskA2AClient:
    """Thin convenience wrapper around official a2a-sdk 1.4.1 Client."""

    def __init__(
        self,
        *,
        timeout: float = A2A_TIMEOUT_SECONDS,
        extra_allowed_urls: set[str] | None = None,
    ) -> None:
        self.timeout = timeout
        self.extra_allowed_urls = extra_allowed_urls

    def _headers(self, bearer_token: str | None) -> dict[str, str]:
        if bearer_token:
            return {"Authorization": f"Bearer {bearer_token}"}
        return {}

    async def send_and_collect(
        self,
        base_url: str,
        text: str,
        *,
        data: dict[str, Any] | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
        bearer_token: str | None = None,
        streaming: bool = True,
    ) -> dict[str, Any]:
        safe_url = assert_allowlisted_url(base_url, extra_allowed=self.extra_allowed_urls)
        headers = self._headers(bearer_token)
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as hc:
            client = await create_client(
                safe_url,
                client_config=ClientConfig(streaming=streaming, httpx_client=hc),
            )
            try:
                req = SendMessageRequest(
                    message=_build_user_message(text, data=data, context_id=context_id, task_id=task_id)
                )
                events: list[dict[str, Any]] = []
                final_task: dict[str, Any] | None = None
                direct_msg: str | None = None

                async for ev in client.send_message(req):
                    if ev.HasField("task"):
                        final_task = extract_task_summary(ev.task)
                        events.append({"type": "task", "status": final_task["status"], "task_id": final_task["task_id"]})
                    elif ev.HasField("status_update"):
                        st = state_name(ev.status_update.status.state)
                        msg = get_message_text(ev.status_update.status.message) if ev.status_update.status.HasField("message") else ""
                        events.append({"type": "status_update", "status": st, "message": msg})
                    elif ev.HasField("artifact_update"):
                        events.append({"type": "artifact_update", "artifact_name": ev.artifact_update.artifact.name})
                    elif ev.HasField("message"):
                        direct_msg = get_message_text(ev.message)
                        events.append({"type": "message", "text": direct_msg})

                if final_task is not None and not final_task["artifacts"]:
                    # Fetch full persisted task snapshot when streaming only delivered events
                    refreshed = await client.get_task(GetTaskRequest(id=final_task["task_id"]))
                    final_task = extract_task_summary(refreshed)
                elif final_task is None and events:
                    last_tid = next((e["task_id"] for e in reversed(events) if "task_id" in e), None)
                    if last_tid:
                        refreshed = await client.get_task(GetTaskRequest(id=last_tid))
                        final_task = extract_task_summary(refreshed)

                return {
                    "task": final_task,
                    "direct_message": direct_msg,
                    "events": events,
                }
            finally:
                await client.close()

    async def stream_events(
        self,
        base_url: str,
        text: str,
        *,
        data: dict[str, Any] | None = None,
        bearer_token: str | None = None,
    ) -> AsyncIterator[StreamResponse]:
        safe_url = assert_allowlisted_url(base_url, extra_allowed=self.extra_allowed_urls)
        async with httpx.AsyncClient(headers=self._headers(bearer_token), timeout=self.timeout) as hc:
            client = await create_client(
                safe_url,
                client_config=ClientConfig(streaming=True, httpx_client=hc),
            )
            try:
                req = SendMessageRequest(message=_build_user_message(text, data=data))
                async for ev in client.send_message(req):
                    yield ev
            finally:
                await client.close()

    async def get_task(self, base_url: str, task_id: str, *, bearer_token: str | None = None) -> dict[str, Any]:
        safe_url = assert_allowlisted_url(base_url, extra_allowed=self.extra_allowed_urls)
        async with httpx.AsyncClient(headers=self._headers(bearer_token), timeout=self.timeout) as hc:
            client = await create_client(safe_url, client_config=ClientConfig(streaming=False, httpx_client=hc))
            try:
                task = await client.get_task(GetTaskRequest(id=task_id))
                return extract_task_summary(task)
            finally:
                await client.close()

    async def cancel_task(self, base_url: str, task_id: str, *, bearer_token: str | None = None) -> dict[str, Any]:
        safe_url = assert_allowlisted_url(base_url, extra_allowed=self.extra_allowed_urls)
        async with httpx.AsyncClient(headers=self._headers(bearer_token), timeout=self.timeout) as hc:
            client = await create_client(safe_url, client_config=ClientConfig(streaming=False, httpx_client=hc))
            try:
                task = await client.cancel_task(CancelTaskRequest(id=task_id))
                return extract_task_summary(task)
            finally:
                await client.close()
