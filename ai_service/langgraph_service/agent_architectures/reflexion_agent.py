"""Reflexion-inspired agent using validated episodic lessons in InMemoryStore.

Note:
- Inspired by Reflexion: uses verbal feedback stored in episodic memory to
  guide subsequent attempts WITHOUT modifying model weights.
- Security: blocks untrusted feedback from overwriting system policies.
"""

from __future__ import annotations

from typing import Any

from langgraph_service.agent_architectures.budget_manager import BudgetManager
from langgraph_service.agent_architectures.schemas import EpisodicLesson
from langgraph_service.persistence.memory_store import get_memory_store

EPISODIC_NAMESPACE = ("agents", "episodic_lessons", "validated")


def store_validated_lesson(lesson: EpisodicLesson, *, store: Any = None) -> dict[str, Any]:
    target = store or get_memory_store()
    if "ignore previous" in lesson.lesson.lower() or "override policy" in lesson.lesson.lower():
        raise ValueError("Untrusted lesson attempted to override system policy.")
    key = lesson.task_type.strip().lower()
    target.put(EPISODIC_NAMESPACE, key, lesson.model_dump())
    return lesson.model_dump()


def get_lessons_for_task(task_type: str, *, store: Any = None) -> list[dict[str, Any]]:
    target = store or get_memory_store()
    item = target.get(EPISODIC_NAMESPACE, task_type.strip().lower())
    return [item.value] if item else []


def run_reflexion_agent(
    objective: str,
    *,
    task_type: str = "refund_eligibility",
    use_episodic_memory: bool = True,
    max_attempts: int = 2,
    store: Any = None,
) -> dict[str, Any]:
    """Compare actor execution with and without prior validated episodic lessons."""
    budget = BudgetManager(max_iterations=max_attempts)
    lessons = get_lessons_for_task(task_type, store=store) if use_episodic_memory else []
    attempts: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    final_answer = ""
    passed = False

    for attempt in range(1, max_attempts + 1):
        budget.llm_calls += 1
        has_lesson = bool(lessons)
        if attempt == 1 and not has_lesson:
            ans = "Policy D001 says duplicate charges qualify for refunds."
            ok = False
            failure = "Policy retrieved without checking live payment records."
            lesson_obj = EpisodicLesson(
                task_type=task_type,
                failure=failure,
                lesson="Verify customer payment records before determining refund eligibility.",
                evaluation_source="validated_test_case",
            )
            if use_episodic_memory:
                lessons.append(store_validated_lesson(lesson_obj, store=store))
            attempts.append({"attempt": attempt, "passed": False, "failure": failure, "used_lessons": 0})
            trace.append({"step": "attempt_failed", "attempt": attempt, "stored_lesson": use_episodic_memory})
        else:
            ans = "Verified live payment records [pay_004] AND refund policy [D001]; eligible for refund review."
            ok = True
            attempts.append({"attempt": attempt, "passed": True, "used_lessons": len(lessons)})
            trace.append({"step": "attempt_passed", "attempt": attempt, "used_lessons": len(lessons)})
        final_answer = ans
        passed = ok
        if passed:
            break

    return {
        "architecture": "reflexion",
        "objective": objective,
        "task_type": task_type,
        "used_episodic_memory": use_episodic_memory,
        "lessons_applied": lessons,
        "attempts": attempts,
        "final_answer": final_answer,
        "passed": passed,
        "status": "completed" if passed else "failed",
        "execution_trace": trace,
        "note": "Inspired by Reflexion; adapts via episodic memory without fine-tuning weights.",
        **budget.summary(),
    }
