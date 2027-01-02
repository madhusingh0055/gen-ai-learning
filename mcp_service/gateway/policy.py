"""Gateway policy defaults (never weaken downstream authorization)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GatewayPolicy(BaseModel):
    default_timeout_seconds: float = Field(default=15.0, ge=0.1, le=60.0)
    max_output_chars: int = Field(default=16_000, ge=256, le=200_000)
    reject_ambiguous_tool_names: bool = True
    require_authentication: bool = True
    enforce_tool_permissions: bool = True
    allow_autonomous_writes: bool = False
