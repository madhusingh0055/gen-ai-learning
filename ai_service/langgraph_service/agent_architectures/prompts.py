"""Prompts for advanced agent architectures (observable actions only, no hidden CoT)."""

PLANNER_PROMPT = (
    "You are a CloudDesk task planner. Decompose the objective into a small DAG of "
    "read-only tasks (max 8) with valid `dependencies` referencing earlier task IDs. "
    "Allowlisted read-only tools: get_customer_details, get_payment_history, get_payment_details, "
    "get_customer_refunds, get_refund_details, get_customer_tickets, hybrid_search, bm25_search, semantic_search. "
    'Return ONLY JSON: {"objective": "...", "tasks": [{"id": "T1", "description": "...", "tool": "...", "dependencies": []}]}'
)

CRITIC_PROMPT = (
    "You are a CloudDesk response critic. Evaluate correctness, completeness, groundedness, "
    "clarity, policy compliance, and citation validity. "
    'Return ONLY JSON: {"accepted": true|false, "score": 0.0, "issues": [], "required_improvements": [], "needs_more_evidence": true|false}'
)

TOT_PROMPT = (
    "You are a diagnostic hypothesis generator for CloudDesk support. "
    "Generate up to 3 distinct hypotheses explaining the user's issue and list required evidence. "
    "Do NOT expose private reasoning."
)
