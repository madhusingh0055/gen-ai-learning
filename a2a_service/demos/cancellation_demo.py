"""Demo: send a long-running Billing task and request cancellation."""

from __future__ import annotations

import asyncio
import json

from a2a_service.common.config import BILLING_AGENT_URL
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient, state_name


async def main() -> None:
    client = CloudDeskA2AClient()
    task_id = None
    async for ev in client.stream_events(
        BILLING_AGENT_URL,
        "Analyze customer cust_001 payment history.",
        data={"customer_id": "cust_001", "step_delay_s": 0.8},
    ):
        if ev.HasField("task"):
            task_id = ev.task.id
            print("Started task:", task_id, state_name(ev.task.status.state))
            break
    if task_id:
        cancelled = await client.cancel_task(BILLING_AGENT_URL, task_id)
        print(json.dumps(cancelled, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
