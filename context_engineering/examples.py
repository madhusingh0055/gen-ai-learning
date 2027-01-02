"""Runnable offline examples demonstrating CloudDesk Context Engineering."""

from __future__ import annotations

import json

from context_engineering.evaluator import run_strategy_evaluation


if __name__ == "__main__":
    print(json.dumps(run_strategy_evaluation(), indent=2))
