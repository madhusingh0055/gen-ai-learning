"""Standalone Customer Support REST API entrypoint."""

from fastapi import FastAPI

from routers import customers, payments, refunds, tickets

app = FastAPI(
    title="Customer Support REST API",
    description="Simple standalone FastAPI backend backed by JSON files.",
    version="1.0.0",
)

app.include_router(customers.router)
app.include_router(payments.router)
app.include_router(refunds.router)
app.include_router(tickets.router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}
