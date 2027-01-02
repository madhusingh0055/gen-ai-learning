"""Cost estimation (never fabricates unconfigured model pricing)."""

from __future__ import annotations

from evaluation.config import configured_pricing_per_1k


def estimate_cost(input_tokens: int, output_tokens: int) -> dict:
    pin, pout = configured_pricing_per_1k()
    if pin is None or pout is None:
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": None,
            "note": "Pricing not configured (set EVAL_PRICE_INPUT_PER_1K / EVAL_PRICE_OUTPUT_PER_1K).",
        }
    cost = (input_tokens / 1000.0) * pin + (output_tokens / 1000.0) * pout
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 6),
        "note": "Estimated from configured per-1K token rates.",
    }
