"""Reusable LCEL Runnable primitives with learning comments and logging.

Key concepts for learning (compared with native Python):
- RunnableSequence (`a | b | c`):
  - The pipe operator `|` builds a RunnableSequence where each step's output
    feeds the next step's input (native Python: `c(b(a(x)))`).
- RunnableLambda:
  - Wraps any plain Python function as a Runnable so it can participate in `|`
    chains, `.batch()`, `.ainvoke()`, and `.stream()`.
- RunnableParallel:
  - Runs independent branches concurrently on the same input and merges their
    outputs into a dict (native Python: `ThreadPoolExecutor` / `asyncio.gather`).
- RunnablePassthrough / RunnablePassthrough.assign():
  - Passes the original input through unchanged, or adds new computed keys
    alongside the existing keys without mutating the original dict.
- RunnableBranch:
  - Deterministic conditional router picking the first matching branch
    (native Python: `if / elif / else`).
  - Note: **Classification** is LLM-driven (interprets meaning); **routing**
    via RunnableBranch is deterministic (strictly checks `intent == "billing"`).
- RunnableConfig:
  - Carries `tags`, `metadata`, `run_name`, and `max_concurrency` to identify
    and control execution without polluting business inputs.
- with_retry() & with_fallbacks():
  - `with_retry()` automatically retries *transient* errors (timeouts, brief
    network failures) — never permanent validation bugs.
  - `with_fallbacks()` runs a backup model (if configured) or a deterministic
    error handler reporting temporary unavailability without fabricating a reply.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)

from langchain_service.chains import build_classification_chain, build_summarization_chain
from langchain_service.model import get_chat_model

# Exceptions considered transient and safe to retry.
TRANSIENT_ERRORS = (TimeoutError, ConnectionError, OSError)

SPECIALIZED_SYSTEM_PROMPTS: dict[str, str] = {
    "billing": (
        "You are a CloudDesk billing support specialist. Respond politely and "
        "concisely about billing or duplicate-charge issues. Ask for a customer "
        "ID or payment ID when needed. Do not invent policies or account data."
    ),
    "refund": (
        "You are a CloudDesk refund support specialist. Respond politely and "
        "concisely about refund requests and next steps. Do not promise refunds "
        "or invent refund policies or account data."
    ),
    "account": (
        "You are a CloudDesk account and security support specialist. Respond "
        "politely and concisely about password, login, or access issues. Do not "
        "invent policies or customer information."
    ),
    "technical": (
        "You are a CloudDesk technical support specialist. Respond politely and "
        "concisely with calm troubleshooting steps (e.g., ask for error details "
        "or version). Do not invent system statuses or customer information."
    ),
    "general": (
        "You are a CloudDesk customer support assistant. Respond politely, "
        "clearly, and concisely to the customer's question without inventing "
        "company policies or customer information."
    ),
}

SENTIMENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify the customer message's sentiment. "
            "Respond with EXACTLY one word: positive, neutral, or negative.",
        ),
        ("human", "{message}"),
    ]
)


def normalize_text(text: str) -> str:
    """Preprocess user input by trimming extra whitespace and normalizing casing."""
    return " ".join(text.strip().split()).lower()


# RunnableLambda examples: preprocessing, output transformation, business rule.
normalize_lambda = RunnableLambda(normalize_text, name="normalize_text")
extract_route_lambda = RunnableLambda(
    lambda intent: intent if intent in SPECIALIZED_SYSTEM_PROMPTS else "general",
    name="map_intent_to_route",
)


def make_runnable_config(
    run_name: str,
    *,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    max_concurrency: int = 3,
) -> RunnableConfig:
    """Build a RunnableConfig carrying tracing tags, metadata, and concurrency cap."""
    return RunnableConfig(
        run_name=run_name,
        tags=tags or ["clouddesk", "langchain"],
        metadata=metadata or {},
        max_concurrency=max_concurrency,
    )


def _extract_token_usage(ai_message: Any) -> dict[str, int] | None:
    """Read token usage from LangChain AIMessage metadata when provided."""
    meta = getattr(ai_message, "usage_metadata", None)
    if isinstance(meta, dict) and meta:
        return {
            "input_tokens": int(meta.get("input_tokens", 0)),
            "output_tokens": int(meta.get("output_tokens", 0)),
            "total_tokens": int(meta.get("total_tokens", 0)),
        }
    resp_meta = getattr(ai_message, "response_metadata", None)
    if isinstance(resp_meta, dict) and isinstance(resp_meta.get("token_usage"), dict):
        tu = resp_meta["token_usage"]
        return {
            "input_tokens": int(tu.get("prompt_tokens", 0)),
            "output_tokens": int(tu.get("completion_tokens", 0)),
            "total_tokens": int(tu.get("total_tokens", 0)),
        }
    return None


def timed_step(label: str, runnable: Runnable) -> Runnable:
    """Wrap any Runnable to log its execution duration (never logging API keys)."""

    def _run(value: Any) -> Any:
        start = time.perf_counter()
        result = runnable.invoke(value)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        print(f"[Chain timing] {label}: {elapsed_ms} ms")
        usage = _extract_token_usage(result)
        if usage is not None:
            print(f"[Token usage] {label}: {usage}")
        return result

    return RunnableLambda(_run, name=f"timed_{label}")


def build_fallback_runnable(label: str) -> Runnable:
    """Deterministic fallback that clearly reports temporary unavailability."""

    def _fallback(_input: Any) -> str:
        print(f"[Fallback executed] {label}: primary model unavailable.")
        return (
            "The AI service is temporarily unavailable right now. "
            "Please try again shortly or contact CloudDesk support directly."
        )

    return RunnableLambda(_fallback, name=f"fallback_{label}")


def attach_retry_and_fallback(
    primary: Runnable,
    *,
    label: str,
    retry_attempts: int = 2,
    fallback_runnable: Runnable | None = None,
    retry_exceptions: tuple[type[BaseException], ...] = TRANSIENT_ERRORS,
) -> Runnable:
    """Attach transient-error retry and fallback behavior to a Runnable."""
    attempt_counter = {"count": 0}

    def _logged_primary(value: Any) -> Any:
        attempt_counter["count"] += 1
        if attempt_counter["count"] > 1:
            print(f"[Retry attempt] {label}: attempt {attempt_counter['count']}")
        return primary.invoke(value)

    # Wrap retry with logging so retry attempts are visible in the terminal.
    retried = RunnableLambda(_logged_primary, name=f"retry_{label}").with_retry(
        retry_if_exception_type=retry_exceptions,
        stop_after_attempt=retry_attempts,
    )

    fallback = fallback_runnable
    if fallback is None:
        fallback_model_name = os.getenv("NVIDIA_FALLBACK_MODEL", "").strip()
        if fallback_model_name:
            # Optional secondary NVIDIA model fallback when explicitly configured.
            from langchain_nvidia_ai_endpoints import ChatNVIDIA
            from config import NVIDIA_API_KEY, NVIDIA_BASE_URL

            print(f"[Fallback configured] {label}: model={fallback_model_name}")
            fallback = ChatNVIDIA(
                model=fallback_model_name,
                api_key=NVIDIA_API_KEY,
                base_url=NVIDIA_BASE_URL,
                temperature=0.3,
                max_tokens=512,
            ) | StrOutputParser()
        else:
            fallback = build_fallback_runnable(label)

    return retried.with_fallbacks([fallback])


def build_sentiment_chain(llm: Any | None = None) -> Runnable:
    """Simple sentiment analysis chain returning 'positive', 'neutral', or 'negative'."""
    model = llm or get_chat_model(temperature=0, max_tokens=16)

    def _clean_sentiment(text: str) -> str:
        cleaned = text.strip().lower().strip(".,!")
        if cleaned in {"positive", "neutral", "negative"}:
            return cleaned
        for label in ("positive", "neutral", "negative"):
            if label in cleaned:
                return label
        return "neutral"

    return RunnableSequence(
        SENTIMENT_PROMPT,
        model,
        StrOutputParser(),
        RunnableLambda(_clean_sentiment, name="normalize_sentiment"),
    )


def build_specialized_response_chain(route: str, llm: Any | None = None) -> Runnable:
    """Create a tailored customer support response chain for a given route."""
    system_text = SPECIALIZED_SYSTEM_PROMPTS.get(route, SPECIALIZED_SYSTEM_PROMPTS["general"])
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_text),
            ("human", "{message}"),
        ]
    )
    model = llm or get_chat_model(temperature=0.3, max_tokens=300)
    return prompt | model | StrOutputParser()


def build_intent_router(
    *,
    route_chains: dict[str, Runnable] | None = None,
    llm: Any | None = None,
) -> RunnableBranch:
    """Build a deterministic RunnableBranch routing on the classified intent."""
    chains = route_chains or {
        route: build_specialized_response_chain(route, llm=llm)
        for route in SPECIALIZED_SYSTEM_PROMPTS
    }

    def _log_route(route_name: str, chain: Runnable) -> Runnable:
        def _run(data: dict[str, Any]) -> Any:
            print(f"[Selected route] {route_name}")
            return chain.invoke(data)

        return RunnableLambda(_run, name=f"route_{route_name}")

    # RunnableBranch evaluates conditions top-to-bottom and runs the first match.
    return RunnableBranch(
        (lambda x: x.get("route") == "billing", _log_route("billing", chains["billing"])),
        (lambda x: x.get("route") == "refund", _log_route("refund", chains["refund"])),
        (lambda x: x.get("route") == "account", _log_route("account", chains["account"])),
        (lambda x: x.get("route") == "technical", _log_route("technical", chains["technical"])),
        _log_route("general", chains["general"]),
    )


def build_parallel_bundle(
    *,
    classification_chain: Runnable | None = None,
    sentiment_chain: Runnable | None = None,
    summary_chain: Runnable | None = None,
) -> RunnableParallel:
    """Run classification, sentiment, and summarization concurrently."""
    cls_chain = classification_chain or build_classification_chain()
    sent_chain = sentiment_chain or build_sentiment_chain()
    sum_chain = summary_chain or build_summarization_chain()
    return RunnableParallel(
        classification=timed_step("classification", cls_chain),
        sentiment=timed_step("sentiment", sent_chain),
        summary=timed_step("summary", sum_chain),
    )


def build_passthrough_example(summary_fn: Callable[[str], str]) -> Runnable:
    """Demonstrate RunnablePassthrough.assign() preserving the original message."""
    return RunnablePassthrough.assign(
        normalized=lambda x: normalize_text(x["message"]),
        summary=lambda x: summary_fn(x["message"]),
    )
