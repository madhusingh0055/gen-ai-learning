"""Minimal FastAPI service exposing /health and /hello."""

from fastapi import FastAPI, HTTPException

from llm import generate_response

app = FastAPI(
    title="NVIDIA NIM AI Service",
    description="Minimal FastAPI wrapper calling NVIDIA NIM via the OpenAI SDK.",
    version="1.0.0",
)

HELLO_PROMPT = "Respond with exactly: Hello World, I am your assistant."


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/hello")
def hello() -> dict[str, str]:
    """Call NVIDIA NIM and return the actual generated response."""
    try:
        text = generate_response(HELLO_PROMPT)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {"response": text}
