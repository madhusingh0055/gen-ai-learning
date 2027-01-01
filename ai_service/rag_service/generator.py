"""Grounded answer generation using the existing NVIDIA NIM chat client."""

from __future__ import annotations

import time
from typing import Any

from openai import APIError
from openai.types.chat import ChatCompletion

import config
from llm import get_client
from rag_service.prompts import UNGROUNDED_SYSTEM_PROMPT, build_rag_prompt


def _call_chat(messages: list[dict[str, str]], *, temperature: float = 0.1) -> tuple[str, dict[str, Any]]:
    client = get_client()
    start = time.perf_counter()
    try:
        # Use client.post to stay jiter-free on Windows Application Control systems.
        completion = client.post(
            "/chat/completions",
            body={
                "model": config.NVIDIA_MODEL,
                "messages": messages,
                # Low temperature keeps factual support answers consistent.
                "temperature": temperature,
                "max_tokens": 512,
            },
            cast_to=ChatCompletion,
        )
    except APIError as exc:
        raise RuntimeError(f"NVIDIA NIM API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to call NVIDIA NIM: {exc}") from exc

    generation_time_ms = round((time.perf_counter() - start) * 1000, 2)

    if not completion.choices or not completion.choices[0].message.content:
        raise RuntimeError("NVIDIA NIM returned an empty response.")

    token_usage = None
    if completion.usage is not None:
        token_usage = {
            "prompt_tokens": completion.usage.prompt_tokens,
            "completion_tokens": completion.usage.completion_tokens,
            "total_tokens": completion.usage.total_tokens,
        }

    return completion.choices[0].message.content.strip(), {
        "generation_time_ms": generation_time_ms,
        "token_usage": token_usage,
    }


def generate_answer(question: str, context: str) -> tuple[str, dict[str, Any]]:
    """Generate a grounded CloudDesk answer using only the supplied context."""
    final_prompt = build_rag_prompt(question, context)
    answer, meta = _call_chat(
        [{"role": "system", "content": final_prompt}],
        temperature=0.1,
    )
    meta["final_prompt"] = final_prompt
    return answer, meta


def generate_ungrounded_answer(question: str) -> tuple[str, dict[str, Any]]:
    """Generate a normal LLM answer WITHOUT retrieved context (for comparison)."""
    return _call_chat(
        [
            {"role": "system", "content": UNGROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ],
        temperature=0.3,
    )
