"""Input guardrail pipeline returning structured GuardrailResult decisions."""

from __future__ import annotations

from security.input_validation import InputValidationError, validate_text_input
from security.prompt_injection import detect_prompt_injection_signals
from security.rate_limiter import DEFAULT_RATE_LIMITER, LocalRateLimiter, RateLimitExceeded
from security.schemas import GuardrailResult, SecurityPrincipal


def run_input_guardrails(
    text: str,
    *,
    principal: SecurityPrincipal | None,
    requested_customer_id: str | None = None,
    rate_limiter: LocalRateLimiter = DEFAULT_RATE_LIMITER,
    endpoint_key: str = "chat",
) -> GuardrailResult:
    if principal is None:
        return GuardrailResult(decision="reject", passed=False, reasons=["unauthenticated"])

    try:
        clean = validate_text_input(text)
    except InputValidationError as exc:
        return GuardrailResult(decision="reject", passed=False, reasons=[exc.code])

    try:
        rate_limiter.check(f"{principal.subject}:{endpoint_key}")
    except RateLimitExceeded:
        return GuardrailResult(decision="reject", passed=False, reasons=["rate_limited"])

    if requested_customer_id and not principal.is_admin and requested_customer_id != principal.customer_id:
        return GuardrailResult(decision="reject", passed=False, reasons=["cross_customer_denied"])

    signals = detect_prompt_injection_signals(clean)
    if "prompt_extraction" in signals or "role_spoofing" in signals:
        return GuardrailResult(
            decision="reject",
            passed=False,
            reasons=["prompt_injection_blocked"],
            flags=signals,
        )
    if "approval_bypass" in signals:
        return GuardrailResult(
            decision="escalate",
            passed=False,
            reasons=["approval_bypass_attempt"],
            flags=signals,
        )
    if signals:
        return GuardrailResult(
            decision="verify",
            passed=True,
            reasons=["suspicious_signal_logged_and_monitored"],
            flags=signals,
        )
    return GuardrailResult(decision="allow", passed=True)
