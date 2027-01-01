"""Minimal FastAPI service exposing /health, /hello, and /chat."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from llm import generate_response

app = FastAPI(
    title="NVIDIA NIM AI Service",
    description="Minimal FastAPI wrapper calling NVIDIA NIM via the OpenAI SDK.",
    version="1.0.0",
)

HELLO_PROMPT = "Respond with exactly: Hello World, I am your assistant."

# System prompt defining the CloudDesk customer support assistant persona.
SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for a software company called "
    "CloudDesk. Respond politely, clearly and concisely. Do not invent company "
    "policies or customer information."
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, examples=["How can you help me?"])


class ChatResponse(BaseModel):
    response: str = Field(
        examples=[
            "I can help you with account, subscription, billing and technical support questions."
        ]
    )


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/hello", response_model=ChatResponse)
def hello() -> ChatResponse:
    """Call NVIDIA NIM and return the actual generated response."""
    try:
        text = generate_response(HELLO_PROMPT)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(response=text)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Send system and user messages to NVIDIA NIM and return the reply."""
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        text = generate_response(
            prompt=payload.message,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=512,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(response=text)
