"""MCP Elicitation helpers using the official FastMCP Context.elicit() API.

Elicitation vs. normal agent clarification:
- Normal agent clarification: The LLM stops its turn and outputs plain text asking
  the user a question in the chat UI.
- MCP Elicitation: The MCP *server* pauses inside a tool call and sends a typed
  `elicitation/create` JSON-RPC request back to the MCP *client* with a schema.
  The client renders/handles the prompt and returns `accept`, `decline`, or `cancel`.

Security rule:
- NEVER request passwords, access tokens, API keys, or secrets through elicitation forms.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from mcp_service.config import validate_identifier

_FORBIDDEN_SECRET_FIELD_SUBSTRINGS = ("password", "passwd", "secret", "token", "api_key", "apikey", "credential", "ssn", "cvv")


class PaymentIdentifierForm(BaseModel):
    """Non-secret typed schema requested via MCP elicitation."""

    payment_id: str = Field(
        description="CloudDesk payment identifier to investigate (e.g. pay_004)."
    )

    @field_validator("payment_id")
    @classmethod
    def _check_safe_id(cls, value: str) -> str:
        return validate_identifier(value, "payment_id")


def assert_no_secret_fields(schema: type[BaseModel]) -> None:
    """Reject elicitation schemas that try to collect secrets or credentials."""
    for field_name in schema.model_fields:
        lower = field_name.lower()
        for bad in _FORBIDDEN_SECRET_FIELD_SUBSTRINGS:
            if bad in lower:
                raise ValueError(
                    f"Elicitation field '{field_name}' is forbidden: do not collect secrets via elicitation."
                )


def client_supports_elicitation(ctx: Any) -> bool:
    """Check whether the connected MCP client declared elicitation capability."""
    if ctx is None:
        return False
    session = getattr(ctx, "session", None)
    if session is None:
        return False
    params = getattr(session, "client_params", None)
    caps = getattr(params, "capabilities", None) if params is not None else None
    return getattr(caps, "elicitation", None) is not None


async def request_payment_id_via_elicitation(
    ctx: Any,
    prompt_message: str = "Please provide the payment ID (for example, pay_004) to investigate.",
) -> dict[str, Any]:
    """Use official ctx.elicit() to ask the client for a payment identifier."""
    assert_no_secret_fields(PaymentIdentifierForm)

    if not client_supports_elicitation(ctx):
        return {
            "status": "unsupported",
            "payment_id": None,
            "message": "Connected MCP client does not declare elicitation capability.",
        }

    result = await ctx.elicit(message=prompt_message, schema=PaymentIdentifierForm)
    action = getattr(result, "action", None)
    if action == "accept":
        data = getattr(result, "data", None)
        pid = data.payment_id if isinstance(data, PaymentIdentifierForm) else None
        if pid is None and isinstance(data, dict):
            pid = validate_identifier(str(data.get("payment_id", "")), "payment_id")
        if not pid:
            return {"status": "invalid", "payment_id": None, "message": "Accepted response was missing payment_id."}
        return {"status": "accepted", "payment_id": pid}
    if action == "decline":
        return {"status": "declined", "payment_id": None, "message": "User declined to provide a payment ID."}
    return {"status": "cancelled", "payment_id": None, "message": "Elicitation was cancelled by the client/user."}
