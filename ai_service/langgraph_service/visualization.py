"""Mermaid diagram generation for LangGraph workflows (no external renderer needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph_service.basic_graph import build_basic_graph, build_chat_graph
from langgraph_service.conditional_graph import build_conditional_graph
from langgraph_service.rag_graph import build_rag_graph
from langgraph_service.support_graph import build_sequential_graph

DIAGRAMS_DIR = Path(__file__).resolve().parent / "diagrams"

GRAPH_BUILDERS: dict[str, Any] = {
    "basic": build_basic_graph,
    "chat": build_chat_graph,
    "sequential": lambda: build_sequential_graph(use_llm=False),
    "conditional": lambda: build_conditional_graph(use_llm=False),
    "support": lambda: build_conditional_graph(use_llm=False),
    "rag": build_rag_graph,
}


def get_mermaid_diagram(graph_name: str) -> str:
    """Return Mermaid source code for the requested graph name."""
    key = graph_name.strip().lower()
    builder_fn = GRAPH_BUILDERS.get(key)
    if builder_fn is None:
        raise ValueError(
            f"Unknown graph '{graph_name}'. Supported: {', '.join(sorted(GRAPH_BUILDERS))}."
        )
    graph = builder_fn()
    return graph.get_graph().draw_mermaid()


def save_all_mermaid_diagrams(output_dir: Path | None = None) -> dict[str, str]:
    """Generate and save `.mmd` Mermaid source files locally for every graph."""
    target = output_dir or DIAGRAMS_DIR
    target.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    for name in ("basic", "sequential", "conditional", "support", "rag"):
        mermaid = get_mermaid_diagram(name)
        path = target / f"{name}.mmd"
        path.write_text(mermaid, encoding="utf-8")
        saved[name] = str(path)
    return saved
