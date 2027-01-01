"""ChatNVIDIA model setup and invocation patterns.

Key concepts for learning:
- Chat models:
  - Accept a list of typed messages (or formatted prompt value) and return an
    AIMessage object containing `.content`, metadata, and optional `.tool_calls`.
- Model abstraction:
  - All LangChain chat models (ChatNVIDIA, ChatOpenAI, etc.) implement the same
    Runnable interface: invoke(), ainvoke(), batch(), and stream().
  - This lets you swap providers without rewriting prompts or chains.
- Execution modes:
  - invoke(input):      synchronous single call -> returns AIMessage.
  - ainvoke(input):     async single call (for FastAPI/async apps) -> AIMessage.
  - batch([i1, i2]):    runs multiple inputs -> returns list[AIMessage].
  - stream(input):      yields AIMessageChunk pieces as tokens arrive.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL, validate_config


def get_chat_model(
    *,
    temperature: float = 0.3,
    max_tokens: int = 512,
    base_url: str | None = None,
) -> ChatNVIDIA:
    """Lazily initialize ChatNVIDIA using existing .env configuration."""
    validate_config()
    return ChatNVIDIA(
        model=NVIDIA_MODEL,
        api_key=NVIDIA_API_KEY,
        base_url=base_url or NVIDIA_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def invoke_model(model_input: Any, *, temperature: float = 0.3) -> AIMessage:
    """Synchronous call. Input: prompt/messages. Output: AIMessage."""
    llm = get_chat_model(temperature=temperature)
    return llm.invoke(model_input)


async def ainvoke_model(model_input: Any, *, temperature: float = 0.3) -> AIMessage:
    """Asynchronous call. Input: prompt/messages. Output: AIMessage."""
    llm = get_chat_model(temperature=temperature)
    return await llm.ainvoke(model_input)


def batch_model(inputs: list[Any], *, temperature: float = 0.3) -> list[AIMessage]:
    """Batch call. Input: list of prompts/messages. Output: list[AIMessage]."""
    llm = get_chat_model(temperature=temperature)
    return llm.batch(inputs)


def stream_model(model_input: Any, *, temperature: float = 0.3) -> Iterator[AIMessageChunk]:
    """Streaming call. Input: prompt/messages. Yields: AIMessageChunk tokens."""
    llm = get_chat_model(temperature=temperature)
    return llm.stream(model_input)
