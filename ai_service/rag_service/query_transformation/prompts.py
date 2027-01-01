"""Prompts and shared LLM helper for query transformation modules."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import APIError
from openai.types.chat import ChatCompletion

import config
from llm import get_client

MAX_QUERY_CHARS = 1000
MAX_GENERATED_QUERIES = 5
MAX_SUBQUESTIONS = 5
LLM_TIMEOUT_SECONDS = 25.0

REWRITE_SYSTEM_PROMPT = (
    "You are a search query rewriting engine for CloudDesk customer support. "
    "Rewrite the user's informal, ambiguous, or poorly worded message into a single "
    "clear, concise retrieval query. "
    "Rules: preserve the user's exact intent; preserve ALL error codes, payment IDs, "
    "customer IDs, plan names, and version numbers verbatim; do NOT invent facts; "
    "do NOT answer the question. Return ONLY the rewritten query text."
)

MULTI_QUERY_SYSTEM_PROMPT = (
    "You are a search query expansion engine for CloudDesk customer support. "
    "Generate {num_queries} distinct alternative search queries capturing different "
    "perspectives of the user's question. Preserve any error codes, IDs, or product names. "
    'Return ONLY valid JSON matching: {{"queries": ["q1", "q2", ...]}}. '
    "No Markdown fences or explanations."
)

HYDE_SYSTEM_PROMPT = (
    "You are writing a short hypothetical CloudDesk support knowledge-base passage "
    "that might answer the user's question. Keep it concise (2-4 sentences). "
    "This passage is ONLY used as a search query embedding, not verified policy."
)

STEP_BACK_SYSTEM_PROMPT = (
    "You are a search strategy assistant for CloudDesk customer support. "
    "Generate ONE broader conceptual step-back question that retrieves supporting "
    "background policy or principles relevant to the user's specific question. "
    "Do NOT answer the question. Return ONLY the step-back question."
)

DECOMPOSE_SYSTEM_PROMPT = (
    "You are a query decomposition engine for CloudDesk customer support. "
    "Break the user's complex question into 2 to {max_subquestions} independent, "
    "self-contained subquestions suitable for document retrieval. "
    "Preserve any error codes, plan names, or IDs. "
    'Return ONLY valid JSON matching: {{"subquestions": ["q1", "q2", ...]}}. '
    "No Markdown fences or explanations."
)

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "You are a conversational query contextualizer for CloudDesk customer support. "
    "Given the recent conversation history and a follow-up user message, rewrite "
    "the follow-up into ONE standalone search query by resolving pronouns and "
    "references (like 'it', 'that', 'my plan'). "
    "Rules: ignore unrelated history; do NOT invent missing details; if the "
    "referenced entity cannot be determined from history, return the original "
    "follow-up unchanged. Return ONLY the standalone query."
)


def clip_query(query: str) -> str:
    clean = query.strip()
    if not clean:
        raise ValueError("Query cannot be empty.")
    return clean[:MAX_QUERY_CHARS]


def call_transform_llm(
    system_prompt: str,
    user_content: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> tuple[str, dict[str, Any]]:
    """Call NVIDIA NIM with timeout and return (text, metadata)."""
    client = get_client().with_options(timeout=LLM_TIMEOUT_SECONDS)
    start = time.perf_counter()
    try:
        # Use client.post to stay jiter-free on Windows Application Control systems.
        completion = client.post(
            "/chat/completions",
            body={
                "model": config.NVIDIA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            cast_to=ChatCompletion,
        )
    except APIError as exc:
        raise RuntimeError(f"NVIDIA NIM API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Query transformation LLM error: {exc}") from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    if not completion.choices or not completion.choices[0].message.content:
        raise RuntimeError("NVIDIA NIM returned an empty transformation response.")

    usage = None
    if completion.usage is not None:
        usage = {
            "prompt_tokens": completion.usage.prompt_tokens,
            "completion_tokens": completion.usage.completion_tokens,
            "total_tokens": completion.usage.total_tokens,
        }
    return completion.choices[0].message.content.strip(), {
        "latency_ms": latency_ms,
        "token_usage": usage,
    }


def dedupe_queries(queries: list[str], *, limit: int) -> list[str]:
    """Remove duplicate or blank queries while preserving order (case-insensitive)."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for q in queries:
        item = " ".join(str(q).strip().split())[:MAX_QUERY_CHARS]
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            cleaned.append(item)
            if len(cleaned) >= limit:
                break
    return cleaned


def parse_json_list_field(raw_text: str, field_name: str) -> list[str]:
    """Parse strict JSON object containing a list of strings under `field_name`."""
    data = json.loads(raw_text)
    if not isinstance(data, dict) or not isinstance(data.get(field_name), list):
        raise ValueError(f"Expected JSON object with list field '{field_name}'.")
    return [str(x) for x in data[field_name]]
