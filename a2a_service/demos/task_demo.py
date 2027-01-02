"""Demo: Supervisor delegates duplicate-payment & refund-eligibility tasks via A2A."""

from __future__ import annotations

import asyncio
import json

from a2a_service.supervisor.orchestration import SupervisorOrchestrator


async def main() -> None:
    orch = SupervisorOrchestrator()
    res = await orch.handle_request(
        "I was charged twice. Investigate my payments and determine refund eligibility.",
        customer_id="cust_001",
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
