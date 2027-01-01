"""OpenAI-compatible tool definitions and registry mapping names to functions.

Key concepts for learning:
- Tool definitions:
  - Descriptions sent to the LLM so it knows which tools exist, when to use
    each one, and what inputs each tool expects.
- JSON schema:
  - Defines the exact parameter names, types, and required fields for each tool.
  - Setting additionalProperties=False prevents unexpected invented arguments.
- Tool registry:
  - A simple Python dictionary mapping tool names (strings chosen by the LLM)
    to the actual Python functions our app is allowed to execute.
- Function arguments:
  - Returned by the LLM as a JSON string; we parse and validate them before
    calling the Python function.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from tools import (
    get_customer_details,
    get_customer_refunds,
    get_customer_tickets,
    get_payment_details,
    get_payment_history,
    get_refund_details,
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_customer_details",
            "description": (
                "Retrieve customer account details (name, email, subscription plan, "
                "status) using customer ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Unique customer identifier (e.g., cust_001 or C001).",
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_payment_history",
            "description": "Retrieve all billing payments for a given customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Unique customer identifier (e.g., cust_001 or C001).",
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_payment_details",
            "description": "Retrieve details and status of a single payment using payment ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payment_id": {
                        "type": "string",
                        "description": "Unique payment identifier (e.g., pay_001 or P001).",
                    }
                },
                "required": ["payment_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_refunds",
            "description": "Retrieve all refund requests and statuses for a given customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Unique customer identifier (e.g., cust_002 or C002).",
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_tickets",
            "description": "Retrieve all support tickets for a given customer ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "Unique customer identifier (e.g., cust_003 or C003).",
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_refund_details",
            "description": "Retrieve details and status of a single refund using refund ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refund_id": {
                        "type": "string",
                        "description": "Unique refund identifier (e.g., ref_001).",
                    }
                },
                "required": ["refund_id"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "get_customer_details": get_customer_details,
    "get_payment_history": get_payment_history,
    "get_payment_details": get_payment_details,
    "get_customer_refunds": get_customer_refunds,
    "get_customer_tickets": get_customer_tickets,
    "get_refund_details": get_refund_details,
}

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    item["function"]["name"]: item["function"]["parameters"]
    for item in TOOL_DEFINITIONS
}


def execute_tool(name: str, raw_arguments: str) -> tuple[dict[str, Any], Any, float]:
    """Validate arguments, execute a registered tool, and measure latency.

    Returns:
        (parsed_arguments, tool_result, latency_ms)
    """
    start = time.perf_counter()

    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {}, {"error": f"Unknown tool requested: '{name}'."}, latency_ms

    try:
        parsed_args = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {}, {"error": f"Invalid JSON arguments for '{name}': {exc}"}, latency_ms

    if not isinstance(parsed_args, dict):
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {}, {"error": f"Arguments for '{name}' must be a JSON object."}, latency_ms

    schema = _TOOL_SCHEMAS[name]
    required = schema.get("required", [])
    properties = schema.get("properties", {})

    missing = [key for key in required if key not in parsed_args or not str(parsed_args[key]).strip()]
    if missing:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return parsed_args, {"error": f"Missing required arguments: {', '.join(missing)}."}, latency_ms

    unexpected = [key for key in parsed_args if key not in properties]
    if unexpected:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return parsed_args, {"error": f"Unexpected arguments: {', '.join(unexpected)}."}, latency_ms

    for key, val in parsed_args.items():
        if not isinstance(val, str):
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return parsed_args, {"error": f"Argument '{key}' must be a string."}, latency_ms

    result = func(**parsed_args)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return parsed_args, result, latency_ms
