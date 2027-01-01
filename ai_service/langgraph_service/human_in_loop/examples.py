"""Independently executable offline examples for Human-in-the-Loop (HITL).

Run directly:
    python -m langgraph_service.human_in_loop.examples
"""

from __future__ import annotations

from langgraph_service.human_in_loop.action_policy import classify_action_risk
from langgraph_service.human_in_loop.interrupts import (
    demo_basic_interrupt,
    demo_node_restart_behavior,
    demo_sequential_multi_interrupt,
    demo_static_breakpoint,
)
from langgraph_service.human_in_loop.support_workflow import describe_langchain_hitl_middleware

if __name__ == "__main__":
    print("Basic interrupt:", demo_basic_interrupt())
    print("Node restart counts:", demo_node_restart_behavior())
    print("Static breakpoint:", demo_static_breakpoint())
    print("Sequential multi-interrupt:", demo_sequential_multi_interrupt())
    print("Policy checks:", {
        "read": classify_action_risk("get_payment_history")["risk_level"],
        "ticket": classify_action_risk("create_support_ticket")["risk_level"],
        "refund": classify_action_risk("create_refund")["risk_level"],
        "delete": classify_action_risk("delete_customer_data")["risk_level"],
        "unknown": classify_action_risk("drop_database")["risk_level"],
    })
    print("LangChain Middleware:", describe_langchain_hitl_middleware())
