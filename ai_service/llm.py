"""Minimal NVIDIA NIM client using the OpenAI-compatible SDK."""

import sys

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletion

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL, validate_config


def get_client() -> OpenAI:
    """Initialize and return the OpenAI client configured for NVIDIA NIM."""
    validate_config()
    return OpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=NVIDIA_API_KEY,
    )


def generate_response(
    prompt: str,
    system_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> str:
    """Send system prompt, prior history, and current user message to NVIDIA NIM."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty.")

    messages: list[dict[str, str]] = []

    # System message: always kept separate and placed first so instructions are
    # never dropped when conversation history is trimmed.
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    # Previous conversation history: because LLMs are stateless between calls,
    # re-sending prior "user" and "assistant" turns is what gives the model
    # conversational context (at the cost of more prompt tokens per turn).
    if history:
        messages.extend(history)

    # Current user message: the latest question or instruction from the user.
    messages.append({"role": "user", "content": clean_prompt})

    client = get_client()
    try:
        # Chat completion: sends the message list to the LLM and receives a
        # structured reply. Using client.post avoids importing openai's
        # streaming module, which unconditionally imports jiter (blocked by
        # Windows Application Control on some systems).
        completion = client.post(
            "/chat/completions",
            body={
                "model": NVIDIA_MODEL,
                "messages": messages,
                # Temperature: controls randomness (0.0 = focused, higher = more creative).
                "temperature": temperature,
                # Max tokens: caps the length of the generated response.
                "max_tokens": max_tokens,
            },
            cast_to=ChatCompletion,
        )
    except APIError as exc:
        raise RuntimeError(f"NVIDIA NIM API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to call NVIDIA NIM: {exc}") from exc

    # Print token usage in the terminal when the API returns usage metadata.
    if completion.usage is not None:
        print(
            "Token usage - "
            f"prompt: {completion.usage.prompt_tokens}, "
            f"completion: {completion.usage.completion_tokens}, "
            f"total: {completion.usage.total_tokens}"
        )

    # Response extraction: read the generated text from the first choice.
    if not completion.choices or not completion.choices[0].message.content:
        raise RuntimeError("NVIDIA NIM returned an empty response.")

    return completion.choices[0].message.content.strip()


if __name__ == "__main__":
    test_prompt = "Respond with exactly: Hello World, I am your assistant."
    try:
        print(generate_response(test_prompt))
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
