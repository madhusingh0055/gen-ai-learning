"""Independently executable query transformation demos.

Run offline demos (identifier preservation, dedupe, fallback, cost table):
    python -m rag_service.query_transformation.examples
"""

from __future__ import annotations

from rag_service.query_transformation.evaluator import (
    check_identifier_preservation,
    subquestion_coverage_rate,
)
from rag_service.query_transformation.prompts import dedupe_queries, parse_json_list_field


def main() -> None:
    print("=== 1. Query Deduplication & Cap ===")
    raw = [
        "Duplicate payment policy",
        "duplicate payment policy",
        "Multiple charges same billing period",
        "Duplicate transaction refund",
        "Extra query dropped by cap",
    ]
    print("Deduped (limit=3):", dedupe_queries(raw, limit=3))

    print("\n=== 2. Structured JSON List Parsing ===")
    print(parse_json_list_field('{"queries": ["Q1", "Q2"]}', "queries"))

    print("\n=== 3. Identifier Preservation (Query Drift Check) ===")
    print(
        "Good rewrite:",
        check_identifier_preservation(
            "Why did my Pro plan stop after PAY-103?",
            ["CloudDesk Pro subscription PAY-103 timeout"],
        ),
    )
    print(
        "Drifted rewrite:",
        check_identifier_preservation(
            "Why did my Pro plan stop after PAY-103?",
            ["CloudDesk subscription payment failure"],
        ),
    )

    print("\n=== 4. Subquestion Coverage ===")
    print(
        "Coverage:",
        subquestion_coverage_rate({"cancel?": True, "refund?": True, "crypto?": False}),
    )

    print("\n=== 5. Transformation Cost Table (before final generation call) ===")
    for name, llm_calls, ret_calls in [
        ("original", 0, 1),
        ("rewrite", 1, 1),
        ("multi_query (3 alt)", 1, 4),
        ("hyde", 1, 1),
        ("step_back", 1, 2),
        ("decomposition (3 sub)", 1, 3),
        ("contextualize", 1, 1),
    ]:
        print(f"  {name:24s} -> transform_llm={llm_calls}, retrievals={ret_calls}")


if __name__ == "__main__":
    main()
