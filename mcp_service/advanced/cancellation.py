"""Cancellation primitives for long-running read-only MCP workflows.

Important distinction:
- Cancelling a read-only investigation stops remaining stages, runs cleanup, and
  returns safe partial results.
- Cancellation does NOT roll back already committed business mutations (writes
  require separate compensating transactions or idempotent approval workflows).
"""

from __future__ import annotations

import asyncio


class CancellationToken:
    """Cooperative cancellation signal backed by asyncio.Event."""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason: str | None = None

    def cancel(self, reason: str = "client_cancelled") -> None:
        self.reason = reason
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()
