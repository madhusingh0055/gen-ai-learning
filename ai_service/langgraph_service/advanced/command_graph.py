"""Command-based state update + routing compared against conditional edges.

Key concepts for learning:
- `Command(update={...}, goto="destination")`:
  - Updates shared state AND jumps to the next node in ONE return statement!
  - Always declare possible destinations via `Command[Literal[...]]` so
    `draw_mermaid()` and graph validators know every possible edge.
- Critical gotcha:
  - `Command` does NOT automatically suppress static outgoing edges declared
    with `builder.add_edge("router", "other")`. Do NOT attach static outgoing
    edges to a `Command` routing node unless you intentionally want BOTH to run!
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_service.nodes import SPECIALIZED_TEMPLATES, _heuristic_intent

RouteTarget = Literal["billing", "refund", "technical", "account", "general"]


class CommandState(TypedDict, total=False):
    message: str
    intent: str
    selected_route: str
    response: str
    execution_trace: Annotated[list[str], add]


def _make_dest_node(name: str):
    def _node(state: CommandState) -> dict[str, Any]:
        key = f"{name}_support"
        return {
            "selected_route": name,
            "response": SPECIALIZED_TEMPLATES.get(key, SPECIALIZED_TEMPLATES["general_support"]),
            "execution_trace": [f"command_dest:{name}"],
        }

    return _node


def build_command_graph():
    """Compile a graph whose entry node uses Command(update=..., goto=...)."""

    def route_support(state: CommandState) -> Command[RouteTarget]:
        intent = _heuristic_intent(state["message"])
        destination: RouteTarget = (
            intent if intent in ("billing", "refund", "technical", "account", "general") else "general"  # type: ignore[assignment]
        )
        # Note: NO static outgoing edges from 'route_support' to avoid dual execution!
        return Command(
            update={
                "intent": intent,
                "execution_trace": [f"route_command->{destination}"],
            },
            goto=destination,
        )

    builder = StateGraph(CommandState)
    builder.add_node("route_support", route_support)
    for dest in ("billing", "refund", "technical", "account", "general"):
        builder.add_node(dest, _make_dest_node(dest))
        builder.add_edge(dest, END)

    builder.add_edge(START, "route_support")
    return builder.compile()


def run_command_graph(message: str) -> dict[str, Any]:
    clean = message.strip()
    if not clean:
        raise ValueError("message cannot be empty.")
    t0 = time.perf_counter()
    out = build_command_graph().invoke({"message": clean, "execution_trace": []})
    return {
        "workflow": "command_routing",
        "message": clean,
        "intent": out.get("intent"),
        "selected_route": out.get("selected_route"),
        "response": out.get("response", ""),
        "execution_trace": out.get("execution_trace", []),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "gotcha_note": "Command does not suppress existing static outgoing edges.",
    }
