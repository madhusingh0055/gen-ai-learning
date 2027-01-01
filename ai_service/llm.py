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


def generate_response(prompt: str) -> str:
    """Send a prompt to NVIDIA NIM and return the generated text."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt cannot be empty.")

    client = get_client()
    try:
        # Call /chat/completions via client.post to avoid importing openai's
        # streaming module, which unconditionally imports jiter (blocked by
        # Windows Application Control on some systems).
        completion = client.post(
            "/chat/completions",
            body={
                "model": NVIDIA_MODEL,
                "messages": [{"role": "user", "content": clean_prompt}],
            },
            cast_to=ChatCompletion,
        )
    except APIError as exc:
        raise RuntimeError(f"NVIDIA NIM API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to call NVIDIA NIM: {exc}") from exc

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
