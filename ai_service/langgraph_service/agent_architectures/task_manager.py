"""DAG task validation, cycle detection, topological sorting & ready-task scheduling."""

from __future__ import annotations

from collections import deque
from typing import Any

from langgraph_service.agent_architectures.schemas import MAX_PLAN_TASKS, ExecutionPlan, PlanTask
from langgraph_service.agentic_rag.retrieval_tools import TOOL_MAP

# Tools allowed inside autonomous/planning workflows (ALL write tools are strictly excluded!).
ALLOWED_PLAN_TOOLS = frozenset(TOOL_MAP.keys()) | {None}


def validate_task_dag(plan: ExecutionPlan) -> dict[str, Any]:
    """Validate tool allowlist, unique IDs, existing dependencies, and acyclicity (Kahn's algo)."""
    if len(plan.tasks) > MAX_PLAN_TASKS:
        raise ValueError(f"Plan exceeds MAX_PLAN_TASKS ({MAX_PLAN_TASKS}).")

    ids = [t.id for t in plan.tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Plan contains duplicate task IDs.")
    id_set = set(ids)

    for task in plan.tasks:
        if task.tool not in ALLOWED_PLAN_TOOLS:
            raise ValueError(
                f"Task '{task.id}' requests unauthorized or unknown tool '{task.tool}'."
            )
        missing = [d for d in task.dependencies if d not in id_set]
        if missing:
            raise ValueError(f"Task '{task.id}' has missing dependency IDs: {missing}.")
        if task.id in task.dependencies:
            raise ValueError(f"Task '{task.id}' cannot depend on itself.")

    # Kahn's topological sort + cycle detection
    in_degree: dict[str, int] = {t.id: len(t.dependencies) for t in plan.tasks}
    children: dict[str, list[str]] = {t.id: [] for t in plan.tasks}
    for t in plan.tasks:
        for dep in t.dependencies:
            children[dep].append(t.id)

    queue = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
    order: list[str] = []
    while queue:
        curr = queue.popleft()
        order.append(curr)
        for nxt in sorted(children[curr]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(plan.tasks):
        cycle_nodes = sorted(tid for tid, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Cyclic task dependency detected involving: {cycle_nodes}.")

    return {"valid": True, "topological_order": order, "task_count": len(plan.tasks)}


def compute_ready_tasks(tasks: list[PlanTask]) -> list[PlanTask]:
    """Return pending tasks whose dependencies are ALL completed (ready for parallel batch)."""
    status_map = {t.id: t.status for t in tasks}
    ready: list[PlanTask] = []
    for t in tasks:
        if t.status != "pending":
            continue
        if any(status_map.get(d) in ("failed", "blocked") for d in t.dependencies):
            continue
        if all(status_map.get(d) == "completed" for d in t.dependencies):
            ready.append(t)
    ready.sort(key=lambda x: (-x.priority, x.id))
    return ready


def propagate_blocked_tasks(tasks: list[PlanTask]) -> list[str]:
    """Mark downstream tasks `blocked` whenever an upstream dependency failed."""
    status_map = {t.id: t.status for t in tasks}
    newly_blocked: list[str] = []
    changed = True
    while changed:
        changed = False
        for t in tasks:
            if t.status == "pending" and any(status_map.get(d) in ("failed", "blocked") for d in t.dependencies):
                t.status = "blocked"
                t.error = "Blocked because an upstream dependency failed."
                status_map[t.id] = "blocked"
                newly_blocked.append(t.id)
                changed = True
    return newly_blocked
