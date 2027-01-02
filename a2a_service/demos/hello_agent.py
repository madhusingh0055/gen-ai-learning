"""Milestone 1: Minimal standalone Hello World A2A Greeting Agent + official client."""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
from a2a.client.card_resolver import A2ACardResolver
from a2a.client.client_factory import ClientConfig, TransportProtocol, create_client
from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.fastapi_routes import add_a2a_routes_to_fastapi
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Message, Role, SendMessageRequest
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT
from fastapi import FastAPI


def build_greeting_agent_card(url: str = "http://127.0.0.1:8100/") -> AgentCard:
    return AgentCard(
        name="Greeting Agent",
        description="Minimal standalone A2A agent that responds to a greeting.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id="greeting",
                name="Greeting",
                description="Respond to a greeting.",
                tags=["hello", "demo"],
                examples=["Hello!"],
            )
        ],
    )


class GreetingAgentExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_text = context.get_user_input() or "friend"
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        if not context.current_task and context.message is not None:
            task = new_task_from_user_message(context.message)
            task.id = task_id
            task.context_id = context_id
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.complete(
            message=updater.new_agent_message([new_text_part(f"Hello from Greeting Agent! You said: {user_text}")])
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id or uuid.uuid4().hex, context.context_id or uuid.uuid4().hex)
        await updater.cancel()


def create_greeting_app(url: str = "http://127.0.0.1:8100/") -> FastAPI:
    app = FastAPI(title="Greeting A2A Agent", version="1.0.0")
    card = build_greeting_agent_card(url=url)
    handler = DefaultRequestHandler(
        agent_executor=GreetingAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"),
    )
    return app


app = create_greeting_app()


async def run_hello_client(base_url: str = "http://127.0.0.1:8100/") -> dict:
    async with httpx.AsyncClient(timeout=10.0) as hc:
        resolver = A2ACardResolver(httpx_client=hc, base_url=base_url)
        card = await resolver.get_agent_card()
        client = await create_client(base_url, client_config=ClientConfig(streaming=False, httpx_client=hc))
        try:
            req = SendMessageRequest(
                message=Message(
                    message_id=uuid.uuid4().hex,
                    role=Role.ROLE_USER,
                    parts=[new_text_part("Hi there, A2A!")],
                )
            )
            replies = []
            async for ev in client.send_message(req):
                if ev.HasField("task") and ev.task.status.HasField("message"):
                    replies.append(get_message_text(ev.task.status.message))
                elif ev.HasField("message"):
                    replies.append(get_message_text(ev.message))
            return {"agent_name": card.name, "skills": [s.id for s in card.skills], "replies": replies}
        finally:
            await client.close()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_hello_client()), indent=2))
