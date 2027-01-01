"""LangChain tools wrapping the existing read-only business backend functions.

Key concepts for learning:
- @tool decorator:
  - Concise way to turn a Python function into a LangChain tool using its
    name, docstring (description), type hints, and optional Pydantic args_schema.
- StructuredTool.from_function():
  - Builds a tool programmatically when you already have a Python callable and
    want to configure name/description/args_schema dynamically.
- BaseTool subclass:
  - Full class-based approach useful when a tool needs custom state, helpers,
    or separate sync/async `_run` / `_arun` logic.
- Tool schemas:
  - LangChain automatically converts type hints + Pydantic `args_schema` into
    an OpenAI-compatible JSON schema via `tool.args_schema.model_json_schema()`.
"""

from __future__ import annotations

from typing import Any, Type

from langchain_core.tools import BaseTool, StructuredTool, tool
from pydantic import BaseModel, ConfigDict, Field

import tools as business_tools


class CustomerIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(
        min_length=1,
        description="Unique customer identifier (e.g., cust_001 or C001).",
    )


class PaymentIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payment_id: str = Field(
        min_length=1,
        description="Unique payment identifier (e.g., pay_001 or P001).",
    )


class RefundIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refund_id: str = Field(
        min_length=1,
        description="Unique refund identifier (e.g., ref_001).",
    )


# ---------------------------------------------------------------------------
# 1. Main implementation using @tool decorator (all 6 read-only tools)
# ---------------------------------------------------------------------------
@tool(args_schema=CustomerIdInput)
def get_customer_details(customer_id: str) -> Any:
    """Retrieve customer account details (name, email, subscription plan, status) by customer ID."""
    return business_tools.get_customer_details(customer_id)


@tool(args_schema=CustomerIdInput)
def get_payment_history(customer_id: str) -> Any:
    """Retrieve all billing payments for a customer ID."""
    return business_tools.get_payment_history(customer_id)


@tool(args_schema=PaymentIdInput)
def get_payment_details(payment_id: str) -> Any:
    """Retrieve details and status of a single payment by payment ID."""
    return business_tools.get_payment_details(payment_id)


@tool(args_schema=CustomerIdInput)
def get_customer_refunds(customer_id: str) -> Any:
    """Retrieve all refund requests and statuses for a customer ID."""
    return business_tools.get_customer_refunds(customer_id)


@tool(args_schema=RefundIdInput)
def get_refund_details(refund_id: str) -> Any:
    """Retrieve details and status of a single refund by refund ID."""
    return business_tools.get_refund_details(refund_id)


@tool(args_schema=CustomerIdInput)
def get_customer_tickets(customer_id: str) -> Any:
    """Retrieve all support tickets for a customer ID."""
    return business_tools.get_customer_tickets(customer_id)


LANGCHAIN_TOOLS: list[BaseTool] = [
    get_customer_details,
    get_payment_history,
    get_payment_details,
    get_customer_refunds,
    get_refund_details,
    get_customer_tickets,
]

LANGCHAIN_TOOL_MAP: dict[str, BaseTool] = {t.name: t for t in LANGCHAIN_TOOLS}


# ---------------------------------------------------------------------------
# 2. Alternative demonstration: StructuredTool.from_function()
# ---------------------------------------------------------------------------
customer_details_structured_tool = StructuredTool.from_function(
    func=business_tools.get_customer_details,
    name="get_customer_details_structured",
    description="Retrieve customer account details using StructuredTool.from_function().",
    args_schema=CustomerIdInput,
)


# ---------------------------------------------------------------------------
# 3. Alternative demonstration: BaseTool subclass
# ---------------------------------------------------------------------------
class GetCustomerDetailsBaseTool(BaseTool):
    name: str = "get_customer_details_base"
    description: str = "Retrieve customer account details using a BaseTool subclass."
    args_schema: Type[BaseModel] = CustomerIdInput

    def _run(self, customer_id: str) -> Any:
        return business_tools.get_customer_details(customer_id)


customer_details_base_tool = GetCustomerDetailsBaseTool()
