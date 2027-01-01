"""MapReduce document summarization using LangGraph `Send`.

Key concepts for learning:
- Map phase: split a large document into chunks and distribute via `Send("map_chunk", ...)`
  (capped to `max_workers`) so chunks summarize concurrently.
- Reduce phase: collect chunk summaries via `merge_by_worker_id` (preserving exact
  source `chunk_index` order!) and generate one consolidated summary.
"""

from __future__ import annotations

import time
from operator import add
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from langgraph_service.advanced.error_handling import merge_by_worker_id
from rag_service.ingestion.chunkers import fixed_size_chunking

MAX_MAP_CHUNKS = 8


class MapReduceState(TypedDict, total=False):
    text: str
    chunk_size: int
    chunk_overlap: int
    simulated_delay_ms: float
    chunks: list[dict[str, Any]]
    chunk_summaries: Annotated[dict[str, dict[str, Any]], merge_by_worker_id]
    final_summary: str
    execution_trace: Annotated[list[str], add]


class ChunkPayload(TypedDict):
    chunk_id: str
    chunk_index: int
    content: str
    simulated_delay_ms: float


def _extractive_chunk_summary(text: str) -> str:
    clean = " ".join(text.strip().split())
    return clean if len(clean) <= 120 else clean[:117] + "..."


def build_map_reduce_graph(
    *,
    summarize_fn: Callable[[str], str] | None = None,
):
    s_fn = summarize_fn or _extractive_chunk_summary

    def split_node(state: MapReduceState) -> dict[str, Any]:
        parts = fixed_size_chunking(
            state["text"],
            chunk_size=int(state.get("chunk_size", 350)),
            chunk_overlap=int(state.get("chunk_overlap", 40)),
        )[:MAX_MAP_CHUNKS]
        chunks = [
            {"chunk_id": f"C{idx:02d}", "chunk_index": idx, "content": p}
            for idx, p in enumerate(parts, start=1)
        ]
        return {"chunks": chunks, "execution_trace": [f"split(chunks={len(chunks)})"]}

    def distribute_chunks(state: MapReduceState) -> list[Send] | str:
        chunks = state.get("chunks", [])
        if not chunks:
            return "reduce"
        delay = float(state.get("simulated_delay_ms", 0.0) or 0.0)
        return [
            Send(
                "map_chunk",
                {
                    "chunk_id": c["chunk_id"],
                    "chunk_index": c["chunk_index"],
                    "content": c["content"],
                    "simulated_delay_ms": delay,
                },
            )
            for c in chunks
        ]

    def map_chunk(payload: ChunkPayload) -> dict[str, Any]:
        delay = float(payload.get("simulated_delay_ms", 0.0) or 0.0)
        if delay > 0:
            time.sleep(delay / 1000.0)
        summary = s_fn(payload["content"])
        return {
            "chunk_summaries": {
                payload["chunk_id"]: {
                    "chunk_index": payload["chunk_index"],
                    "summary": summary,
                }
            },
            "execution_trace": [f"map:{payload['chunk_id']}"],
        }

    def reduce_node(state: MapReduceState) -> dict[str, Any]:
        ordered = sorted(
            (state.get("chunk_summaries") or {}).values(),
            key=lambda item: int(item["chunk_index"]),
        )
        if not ordered:
            return {"final_summary": "", "execution_trace": ["reduce_empty"]}
        merged = " | ".join(f"[{item['chunk_index']}] {item['summary']}" for item in ordered)
        final = s_fn(merged) if len(merged) > 600 else merged
        return {"final_summary": final, "execution_trace": [f"reduce(n={len(ordered)})"]}

    b = StateGraph(MapReduceState)
    b.add_node("split", split_node)
    b.add_node("map_chunk", map_chunk)
    b.add_node("reduce", reduce_node)
    b.add_edge(START, "split")
    b.add_conditional_edges("split", distribute_chunks, ["map_chunk", "reduce"])
    b.add_edge("map_chunk", "reduce")
    b.add_edge("reduce", END)
    return b.compile()


def run_map_reduce(
    text: str,
    *,
    chunk_size: int = 350,
    chunk_overlap: int = 40,
    simulated_delay_ms: float = 0.0,
    summarize_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    clean = text.strip()
    if not clean:
        raise ValueError("text cannot be empty.")
    t0 = time.perf_counter()
    out = build_map_reduce_graph(summarize_fn=summarize_fn).invoke(
        {
            "text": clean,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "simulated_delay_ms": simulated_delay_ms,
            "chunk_summaries": {},
            "execution_trace": [],
        }
    )
    return {
        "workflow": "map_reduce",
        "chunks_count": len(out.get("chunks", [])),
        "chunk_summaries": out.get("chunk_summaries", {}),
        "final_summary": out.get("final_summary", ""),
        "execution_trace": out.get("execution_trace", []),
        "execution_time_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def compare_sequential_vs_map_reduce(
    text: str,
    *,
    chunk_size: int = 350,
    chunk_overlap: int = 40,
    simulated_delay_ms: float = 25.0,
) -> dict[str, Any]:
    parts = fixed_size_chunking(text.strip(), chunk_size=chunk_size, chunk_overlap=chunk_overlap)[:MAX_MAP_CHUNKS]
    t_seq = time.perf_counter()
    seq_summaries = []
    for p in parts:
        if simulated_delay_ms > 0:
            time.sleep(simulated_delay_ms / 1000.0)
        seq_summaries.append(_extractive_chunk_summary(p))
    seq_ms = round((time.perf_counter() - t_seq) * 1000, 2)

    mr = run_map_reduce(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        simulated_delay_ms=simulated_delay_ms,
    )
    return {
        "chunks_count": len(parts),
        "simulated_delay_ms_per_chunk": simulated_delay_ms,
        "sequential_ms": seq_ms,
        "map_reduce_ms": mr["execution_time_ms"],
        "speedup_ratio": round(seq_ms / max(0.01, mr["execution_time_ms"]), 2),
        "final_summary": mr["final_summary"],
    }
