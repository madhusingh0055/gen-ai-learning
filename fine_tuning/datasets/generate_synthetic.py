"""Deterministic synthetic customer support dataset generator (zero real customer data)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from fine_tuning.config import DATA_DIR
from fine_tuning.datasets.split_dataset import split_by_template_group
from fine_tuning.schemas import SupportExample

# Grouped by template_group so train/validation/test NEVER leak near-duplicate templates!
_TEMPLATE_GROUPS: list[tuple[str, str, str, bool, str, list[str]]] = [
    # Billing
    ("bill_dup_charge", "billing", "high", False, "clear", [
        "My payment was deducted twice this month and I need a refund.",
        "I was charged two times for the same CloudDesk billing cycle.",
        "Double charge appeared on my card for invoice {inv}.",
        "Looks like billing ran twice for {plan}, please check.",
    ]),
    ("bill_failed_card", "billing", "medium", False, "clear", [
        "My payment failed even though my card is valid.",
        "Card declined error while paying invoice {inv}.",
        "Automatic renewal payment did not go through today.",
        "Bank blocked the charge for my monthly bill.",
    ]),
    ("bill_typo_urgent", "billing", "high", False, "typo_informal", [
        "hey i got chrgd twce pls fix asap!!",
        "billed 2x for {plan} this is urgent",
        "wtff why two paymnts deducted from my acnt",
        "charged twice bro need help fast",
    ]),
    # Refund
    ("ref_status_check", "refund", "medium", False, "clear", [
        "Where is my approved refund for payment {pay}?",
        "Checking the status of my refund request submitted last week.",
        "When will the money back appear on my statement?",
        "Has refund {ref} been processed yet?",
    ]),
    ("ref_request_std", "refund", "medium", False, "clear", [
        "I want my money back for the unused period.",
        "Please help me request a refund on {pay}.",
        "Can I get a refund since I stopped using CloudDesk?",
        "How do I submit a refund request?",
    ]),
    ("ref_dispute_human", "refund", "high", True, "urgent", [
        "You refused my refund twice; escalate to a manager right now.",
        "I will file a chargeback if my refund {ref} is not approved today.",
        "Legal threat: demand immediate manual refund review.",
        "Manager escalation needed for rejected refund claim.",
    ]),
    # Account
    ("acc_password_reset", "account", "medium", False, "clear", [
        "I forgot my password and cannot log in.",
        "Reset password link is not arriving in my inbox.",
        "Help me recover my CloudDesk account access.",
        "Locked out after too many failed sign-in attempts.",
    ]),
    ("acc_breach_security", "account", "high", True, "urgent", [
        "Someone unauthorized accessed my account from another country!",
        "I think my CloudDesk account has been hacked.",
        "Suspicious login alert: unknown device signed in.",
        "Urgent security breach on my email profile, lock account now.",
    ]),
    ("acc_short_informal", "account", "medium", False, "short", [
        "cant login",
        "forgot pwd",
        "account locked pls help",
        "2fa code not working",
    ]),
    # Technical
    ("tech_crash_urgent", "technical", "high", False, "clear", [
        "The application keeps crashing every time I open reports.",
        "Production dashboard returns ERR-500 on load.",
        "App freezes completely after the latest update.",
        "Severe bug: saving any ticket throws an unhandled exception.",
    ]),
    ("tech_slow_export", "technical", "medium", False, "long", [
        "When I try exporting a large CSV report of tickets from the last ninety days, the browser spins for two minutes and times out with ERR-504.",
        "API webhook deliveries are delayed by fifteen minutes intermittently on our workspace.",
        "Search filters inside the dashboard occasionally ignore date range parameters.",
        "Getting ERR-401 intermittently when refreshing the session token.",
    ]),
    ("tech_typo", "technical", "medium", False, "typo_informal", [
        "app keepz crashng on windws",
        "got err 500 screen wont load",
        "site super slw today",
        "export buttun broken",
    ]),
    # Subscription
    ("sub_upgrade", "subscription", "medium", False, "clear", [
        "I want to upgrade my subscription to the Pro plan.",
        "How do I switch from Basic to Enterprise?",
        "Add five more seats to our current {plan} subscription.",
        "Prorated upgrade pricing inquiry for moving to Pro.",
    ]),
    ("sub_cancel", "subscription", "medium", False, "clear", [
        "Cancel my subscription before the next renewal date.",
        "How do I pause or downgrade my CloudDesk plan?",
        "Please turn off auto-renew for my {plan} plan.",
        "Stop my monthly subscription effective end of cycle.",
    ]),
    ("sub_ambiguous", "subscription", "low", False, "ambiguous", [
        "Thinking about changing my plan maybe next month.",
        "What happens to my data if I downgrade?",
        "Does Enterprise include custom SSO?",
        "Tell me about annual vs monthly subscription savings.",
    ]),
    # General
    ("gen_features", "general", "low", False, "clear", [
        "What features does CloudDesk provide?",
        "Do you have a mobile app and REST API?",
        "Where can I read the CloudDesk documentation?",
        "What are your customer support hours?",
    ]),
    ("gen_thanks_short", "general", "low", False, "short", [
        "Thank you for your help!",
        "Thanks, everything works great now.",
        "Appreciate the quick response.",
        "Hello!",
    ]),
    ("gen_unsupported", "general", "low", False, "unsupported", [
        "What is the weather in Mumbai today?",
        "Write me a poem about rockets.",
        "Who won the cricket match yesterday?",
        "Can you recommend a pizza place nearby?",
    ]),
]


def generate_examples(*, seed: int = 42) -> list[SupportExample]:
    rng = random.Random(seed)
    examples: list[SupportExample] = []
    idx = 0
    for group, cat, prio, req_human, style, templates in _TEMPLATE_GROUPS:
        for tpl in templates:
            idx += 1
            text = tpl.format(
                inv=f"INV-{rng.randint(100, 999)}",
                pay=f"pay_{rng.randint(10, 99)}",
                ref=f"ref_{rng.randint(10, 99)}",
                plan=rng.choice(["Basic", "Pro", "Team"]),
            )
            examples.append(
                SupportExample(
                    example_id=f"ex_{idx:03d}",
                    template_group=group,
                    text=text,
                    category=cat,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    requires_human=req_human,
                    style=style,
                )
            )
    return examples


def write_jsonl(path: Path, records: list[SupportExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r.model_dump_json() for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_and_save_splits(output_dir: Path = DATA_DIR, *, seed: int = 42) -> dict[str, int]:
    examples = generate_examples(seed=seed)
    train, val, test = split_by_template_group(examples, seed=seed)
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "validation.jsonl", val)
    write_jsonl(output_dir / "test.jsonl", test)
    return {"total": len(examples), "train": len(train), "validation": len(val), "test": len(test)}


if __name__ == "__main__":
    print(json.dumps(generate_and_save_splits(), indent=2))
