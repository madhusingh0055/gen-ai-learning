"""Demo: discover Billing and Refund Agent Cards over allowlisted localhost URLs."""

from __future__ import annotations

import asyncio
import json

from a2a_service.supervisor.orchestration import SupervisorOrchestrator


async def main() -> None:
    orch = SupervisorOrchestrator()
    print(json.dumps(await orch.list_discovered_agents(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
