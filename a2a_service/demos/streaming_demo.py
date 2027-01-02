"""Demo: stream live A2A status updates and artifacts from Billing Agent."""

from __future__ import annotations

import asyncio
import json

from a2a_service.common.config import BILLING_AGENT_URL
from a2a_service.supervisor.a2a_client import CloudDeskA2AClient, state_name


async def main() -> None:
    client = CloudDeskA2AClient()
    async for ev in client.stream_events(
        BILLING_AGENT_URL,
        "Analyze customer cust_001 payment history for duplicate transactions.",
        data={"customer_id": "cust_001", "step_delay_s": 0.2},
    ):
        if ev.HasField("status_update"):
            print(json.dumps({"event": "status_update", "state": state_name(ev.status_update.status.state)}))
        elif ev.HasField("artifact_update"):
            print(json.dumps({"event": "artifact_update", "name": ev.artifact_update.artifact.name}))
        elif ev.HasField("task"):
            print(json.dumps({"event": "task", "id": ev.task.id, "state": state_name(ev.task.status.state)}))


if __name__ == "__main__":
    asyncio.run(main())
