"""LangGraph Supervisor + Specialist Agent workflow routed through MCPGateway.

Architecture:
- Billing Agent -> Billing MCP Server (`get_payment_history`, `get_customer_refunds`)
- Account Agent -> Customer MCP Server (`get_customer_details`)
- Knowledge Agent -> Knowledge MCP Server (`retrieve_policy`)
- Verification Agent -> checks gathered evidence (never invents customer records)
- Supervisor -> delegates and synthesizes a grounded final response

All tool calls pass through MCPGateway so authentication, authorization,
tracing, metrics, and audit logging are enforced uniformly.
"""

from __future__ import annotations

import uuid
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from mcp_service.gateway.app import MCPGateway
from mcp_service.security.authentication import AuthenticatedPrincipal


class SupervisorMCPState(TypedDict, total=False):
    request_id: str
    correlation_id: str
    message: str
    customer_id: str
    billing_findings: dict[str, Any]
    account_findings: dict[str, Any]
    policy_findings: dict[str, Any]
    verification: dict[str, Any]
    response: str
    execution_trace: list[str]


def _extract_list(gateway_res: dict[str, Any], key: str | None = None) -> list[dict[str, Any]]:
    if not gateway_res.get("ok"):
        return []
    payload = gateway_res.get("result")
    if isinstance(payload, dict):
        if "structured_content" in payload and isinstance(payload["structured_content"], dict):
            sc = payload["structured_content"]
            if "result" in sc and isinstance(sc["result"], list):
                return sc["result"]
        if key and isinstance(payload.get(key), list):
            return payload[key]
        if isinstance(payload.get("content"), list):
            return payload["content"]
    if isinstance(payload, list):
        return payload
    return []


def _extract_dict(gateway_res: dict[str, Any]) -> dict[str, Any]:
    if not gateway_res.get("ok"):
        return {}
    payload = gateway_res.get("result")
    if isinstance(payload, dict):
        if isinstance(payload.get("structured_content"), dict):
            return payload["structured_content"]
        if isinstance(payload.get("content"), dict):
            return payload["content"]
        return payload
    return {}


async def run_supervisor_mcp_workflow(
    message: str,
    *,
    customer_id: str,
    gateway: MCPGateway,
    principal: AuthenticatedPrincipal,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Run the 5-node Supervisor -> Billing/Account/Knowledge -> Verification -> Respond graph."""
    req_id = request_id or uuid.uuid4().hex[:12]

    async def billing_agent_node(state: SupervisorMCPState) -> dict[str, Any]:
        p_res = await gateway.invoke_tool(
            "get_payment_history",
            {"customer_id": state["customer_id"]},
            server_id="billing",
            principal=principal,
            agent_name="billing_agent",
            request_id=req_id,
            correlation_id=req_id,
        )
        r_res = await gateway.invoke_tool(
            "get_customer_refunds",
            {"customer_id": state["customer_id"]},
            server_id="billing",
            principal=principal,
            agent_name="billing_agent",
            request_id=req_id,
            correlation_id=req_id,
        )
        payments = _extract_list(p_res)
        refunds = _extract_list(r_res)

        groups: dict[tuple[str, float], list[str]] = {}
        for p in payments:
            if str(p.get("status", "")).lower() in ("succeeded", "completed"):
                period = str(p.get("billing_period", ""))
                amt = float(p.get("amount", 0.0))
                pid = str(p.get("payment_id", p.get("id", "")))
                groups.setdefault((period, amt), []).append(pid)
        duplicates = [
            {"billing_period": per, "amount": amt, "payment_ids": ids}
            for (per, amt), ids in groups.items()
            if len(ids) > 1
        ]
        trace = list(state.get("execution_trace", [])) + ["billing_agent"]
        return {
            "billing_findings": {
                "payments_ok": p_res.get("ok", False),
                "payment_count": len(payments),
                "refund_count": len(refunds),
                "duplicate_payments": duplicates,
                "errors": [r.get("error") for r in (p_res, r_res) if not r.get("ok")],
            },
            "execution_trace": trace,
        }

    async def account_agent_node(state: SupervisorMCPState) -> dict[str, Any]:
        c_res = await gateway.invoke_tool(
            "get_customer_details",
            {"customer_id": state["customer_id"]},
            server_id="customer",
            principal=principal,
            agent_name="account_agent",
            request_id=req_id,
            correlation_id=req_id,
        )
        trace = list(state.get("execution_trace", [])) + ["account_agent"]
        return {
            "account_findings": {
                "ok": c_res.get("ok", False),
                "customer": _extract_dict(c_res),
                "error": None if c_res.get("ok") else c_res.get("error"),
            },
            "execution_trace": trace,
        }

    async def knowledge_agent_node(state: SupervisorMCPState) -> dict[str, Any]:
        k_res = await gateway.invoke_tool(
            "retrieve_policy",
            {"topic": "refunds"},
            server_id="knowledge",
            principal=principal,
            agent_name="knowledge_agent",
            request_id=req_id,
            correlation_id=req_id,
        )
        doc = _extract_dict(k_res)
        trace = list(state.get("execution_trace", [])) + ["knowledge_agent"]
        return {
            "policy_findings": {
                "ok": k_res.get("ok", False),
                "uri": doc.get("uri", "policy://refunds"),
                "excerpt": str(doc.get("content", ""))[:400],
                "error": None if k_res.get("ok") else k_res.get("error"),
            },
            "execution_trace": trace,
        }

    async def verification_agent_node(state: SupervisorMCPState) -> dict[str, Any]:
        b = state.get("billing_findings", {})
        k = state.get("policy_findings", {})
        evidence_complete = bool(b.get("payments_ok") and k.get("ok"))
        trace = list(state.get("execution_trace", [])) + ["verification_agent"]
        return {
            "verification": {
                "evidence_complete": evidence_complete,
                "duplicate_found": len(b.get("duplicate_payments", [])) > 0,
                "policy_retrieved": bool(k.get("ok")),
                "grounded": evidence_complete,
            },
            "execution_trace": trace,
        }

    async def supervisor_synthesize_node(state: SupervisorMCPState) -> dict[str, Any]:
        b = state.get("billing_findings", {})
        k = state.get("policy_findings", {})
        v = state.get("verification", {})
        dups = b.get("duplicate_payments", [])
        if dups:
            grp = dups[0]
            summary = (
                f"Investigation for {state['customer_id']} found duplicate successful payments "
                f"{grp['payment_ids']} of {grp['amount']} for billing period {grp['billing_period']}. "
                f"Existing refunds on file: {b.get('refund_count', 0)}. "
                f"Per {k.get('uri', 'policy://refunds')}, duplicate charges are eligible for refund review "
                "(any actual refund write requires human approval)."
            )
        elif b.get("payments_ok"):
            summary = (
                f"Investigation for {state['customer_id']} reviewed {b.get('payment_count', 0)} payment(s) "
                "and found no duplicate successful charges. "
                f"Existing refunds on file: {b.get('refund_count', 0)}."
            )
        else:
            summary = (
                f"Could not complete payment verification for {state['customer_id']}: "
                f"{b.get('errors') or ['backend unavailable']}. No records were invented."
            )
        trace = list(state.get("execution_trace", [])) + ["supervisor"]
        return {"response": summary, "execution_trace": trace}

    builder = StateGraph(SupervisorMCPState)
    builder.add_node("billing", billing_agent_node)
    builder.add_node("account", account_agent_node)
    builder.add_node("knowledge", knowledge_agent_node)
    builder.add_node("verify", verification_agent_node)
    builder.add_node("supervisor", supervisor_synthesize_node)

    builder.add_edge(START, "billing")
    builder.add_edge("billing", "account")
    builder.add_edge("account", "knowledge")
    builder.add_edge("knowledge", "verify")
    builder.add_edge("verify", "supervisor")
    builder.add_edge("supervisor", END)

    graph = builder.compile()
    result = await graph.ainvoke(
        {
            "request_id": req_id,
            "correlation_id": req_id,
            "message": message,
            "customer_id": customer_id,
            "execution_trace": [],
        }
    )
    return {
        "request_id": req_id,
        "correlation_id": req_id,
        "customer_id": customer_id,
        "response": result["response"],
        "billing_findings": result.get("billing_findings"),
        "account_findings": result.get("account_findings"),
        "policy_findings": result.get("policy_findings"),
        "verification": result.get("verification"),
        "execution_trace": result.get("execution_trace", []),
        "traces": gateway.trace_store.get(req_id),
    }
