"""Customer support workflows built with advanced LCEL Runnables.

Demonstrates:
- RunnableSequence (`|`)
- RunnableLambda (preprocessing & shaping)
- RunnableParallel (concurrent classification, sentiment, summary)
- RunnablePassthrough / .assign() (preserving original input)
- RunnableBranch (deterministic routing from LLM-classified intent)
- RunnableConfig (tags, metadata, run_name, max_concurrency)
- Sequential vs. parallel latency benchmarking
- Workflow graph inspection via `.get_graph()`
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from langchain_service.chains import build_classification_chain, build_summarization_chain
from langchain_service.runnables import (
    SPECIALIZED_SYSTEM_PROMPTS,
    build_intent_router,
    build_parallel_bundle,
    build_sentiment_chain,
    make_runnable_config,
    normalize_text,
    timed_step,
)


def _format_parallel_output(data: dict[str, Any]) -> dict[str, Any]:
    cls = data["classification"]
    intent = cls.intent.value if hasattr(cls, "intent") else cls["intent"]
    priority = cls.priority.value if hasattr(cls, "priority") else cls["priority"]
    return {
        "message": data["message"],
        "intent": intent,
        "priority": priority,
        "sentiment": data["sentiment"],
        "summary": data["summary"],
    }


def _route_from_intent(intent: str) -> str:
    return intent if intent in SPECIALIZED_SYSTEM_PROMPTS else "general"


def build_parallel_analysis_workflow(
    *,
    classification_chain: Runnable | None = None,
    sentiment_chain: Runnable | None = None,
    summary_chain: Runnable | None = None,
) -> Runnable:
    """Preserve original message while running 3 analyses in parallel."""
    parallel = build_parallel_bundle(
        classification_chain=classification_chain,
        sentiment_chain=sentiment_chain,
        summary_chain=summary_chain,
    )
    return (
        RunnablePassthrough.assign(
            normalized_message=lambda x: normalize_text(x["message"])
        )
        | RunnablePassthrough.assign(analysis=parallel)
        | RunnableLambda(
            lambda x: _format_parallel_output(
                {
                    "message": x["message"],
                    "classification": x["analysis"]["classification"],
                    "sentiment": x["analysis"]["sentiment"],
                    "summary": x["analysis"]["summary"],
                }
            ),
            name="combine_parallel_outputs",
        )
    )


def build_routing_workflow(
    *,
    classification_chain: Runnable | None = None,
    route_chains: dict[str, Runnable] | None = None,
) -> Runnable:
    """Classify a message and deterministically route to a specialized chain."""
    cls_chain = classification_chain or build_classification_chain()
    router = build_intent_router(route_chains=route_chains)

    return (
        RunnablePassthrough.assign(
            classification=timed_step("classification", cls_chain)
        )
        | RunnablePassthrough.assign(
            intent=lambda x: (
                x["classification"].intent.value
                if hasattr(x["classification"], "intent")
                else x["classification"]["intent"]
            ),
            priority=lambda x: (
                x["classification"].priority.value
                if hasattr(x["classification"], "priority")
                else x["classification"]["priority"]
            ),
        )
        | RunnablePassthrough.assign(
            route=lambda x: _route_from_intent(x["intent"])
        )
        | RunnablePassthrough.assign(response=router)
        | RunnableLambda(
            lambda x: {
                "message": x["message"],
                "intent": x["intent"],
                "priority": x["priority"],
                "route": x["route"],
                "response": x["response"],
            },
            name="format_route_output",
        )
    )


def build_complaint_analysis_workflow(
    *,
    classification_chain: Runnable | None = None,
    sentiment_chain: Runnable | None = None,
    summary_chain: Runnable | None = None,
    route_chains: dict[str, Runnable] | None = None,
) -> Runnable:
    """Full pipeline: normalize -> preserve -> parallel -> combine -> route -> reply."""
    parallel_workflow = build_parallel_analysis_workflow(
        classification_chain=classification_chain,
        sentiment_chain=sentiment_chain,
        summary_chain=summary_chain,
    )
    router = build_intent_router(route_chains=route_chains)

    return (
        parallel_workflow
        | RunnablePassthrough.assign(
            route=lambda x: _route_from_intent(x["intent"])
        )
        | RunnablePassthrough.assign(response=router)
        | RunnableLambda(
            lambda x: {
                "message": x["message"],
                "intent": x["intent"],
                "sentiment": x["sentiment"],
                "priority": x["priority"],
                "summary": x["summary"],
                "route": x["route"],
                "response": x["response"],
            },
            name="format_analysis_output",
        )
    )


def run_parallel_analysis(message: str) -> dict[str, Any]:
    """Execute parallel complaint analysis with RunnableConfig."""
    config = make_runnable_config(
        "clouddesk_parallel_analysis",
        tags=["parallel", "analysis"],
        metadata={"workflow": "parallel_analysis"},
        max_concurrency=3,
    )
    start = time.perf_counter()
    result = build_parallel_analysis_workflow().invoke(
        {"message": message.strip()}, config=config
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(f"[Workflow completed] parallel_analysis: {elapsed_ms} ms")
    return result


def run_routed_response(message: str) -> dict[str, Any]:
    """Execute intent classification + RunnableBranch routing."""
    config = make_runnable_config(
        "clouddesk_intent_routing",
        tags=["routing", "branch"],
        metadata={"workflow": "intent_routing"},
    )
    start = time.perf_counter()
    result = build_routing_workflow().invoke(
        {"message": message.strip()}, config=config
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[Workflow completed] intent_routing (route={result['route']}): {elapsed_ms} ms"
    )
    return result


def run_complaint_analysis(message: str) -> dict[str, Any]:
    """Execute the complete customer complaint analysis & response workflow."""
    config = make_runnable_config(
        "clouddesk_complaint_analysis",
        tags=["analyze", "parallel", "routing"],
        metadata={"workflow": "complaint_analysis"},
        max_concurrency=3,
    )
    start = time.perf_counter()
    result = build_complaint_analysis_workflow().invoke(
        {"message": message.strip()}, config=config
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    print(
        f"[Workflow completed] complaint_analysis (route={result['route']}): {elapsed_ms} ms"
    )
    return result


def benchmark_sequential_vs_parallel(
    message: str,
    *,
    classification_chain: Runnable | None = None,
    sentiment_chain: Runnable | None = None,
    summary_chain: Runnable | None = None,
) -> dict[str, Any]:
    """Compare actual sequential vs. parallel latency for the same 3 chains."""
    clean_message = message.strip()
    inp = {"message": clean_message}

    cls_chain = classification_chain or build_classification_chain()
    sent_chain = sentiment_chain or build_sentiment_chain()
    sum_chain = summary_chain or build_summarization_chain()

    # Sequential execution
    seq_start = time.perf_counter()
    seq_cls = cls_chain.invoke(inp)
    seq_sent = sent_chain.invoke(inp)
    seq_sum = sum_chain.invoke(inp)
    sequential_ms = round((time.perf_counter() - seq_start) * 1000, 2)

    # Parallel execution
    parallel = build_parallel_bundle(
        classification_chain=cls_chain,
        sentiment_chain=sent_chain,
        summary_chain=sum_chain,
    )
    config = make_runnable_config(
        "clouddesk_benchmark_parallel",
        tags=["benchmark", "parallel"],
        max_concurrency=3,
    )
    par_start = time.perf_counter()
    par_out = parallel.invoke(inp, config=config)
    parallel_ms = round((time.perf_counter() - par_start) * 1000, 2)

    speedup = round(sequential_ms / parallel_ms, 2) if parallel_ms > 0 else 0.0
    print(
        f"[Benchmark] sequential={sequential_ms} ms, parallel={parallel_ms} ms, "
        f"speedup={speedup}x"
    )

    cls_val = par_out["classification"]
    return {
        "message": clean_message,
        "sequential_ms": sequential_ms,
        "parallel_ms": parallel_ms,
        "speedup": speedup,
        "results": {
            "intent": cls_val.intent.value if hasattr(cls_val, "intent") else cls_val["intent"],
            "priority": cls_val.priority.value if hasattr(cls_val, "priority") else cls_val["priority"],
            "sentiment": par_out["sentiment"],
            "summary": par_out["summary"],
        },
        "sequential_summary_preview": str(seq_sum)[:120],
        "sequential_sentiment": seq_sent,
        "sequential_intent": seq_cls.intent.value if hasattr(seq_cls, "intent") else seq_cls["intent"],
    }


def get_workflow_graph_text(workflow: Runnable) -> str:
    """Return an ASCII/Mermaid visualization of a Runnable workflow graph."""
    graph = workflow.get_graph()
    try:
        return graph.draw_ascii()
    except Exception:
        # Fallback when optional 'grandalf' package is not installed.
        return graph.draw_mermaid()
