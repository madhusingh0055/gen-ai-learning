"""Training loss monitoring & non-finite loss detection callback helpers."""

from __future__ import annotations

import math
from typing import Any


def check_finite_loss(loss: float) -> None:
    if not math.isfinite(loss):
        raise ValueError(f"Non-finite training loss detected: {loss}. Aborting run to prevent corrupted weights.")


class LocalTrainingTracker:
    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []

    def log_step(self, step: int, *, train_loss: float, val_loss: float | None = None, learning_rate: float | None = None) -> None:
        check_finite_loss(train_loss)
        if val_loss is not None:
            check_finite_loss(val_loss)
        self.history.append(
            {
                "step": step,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6) if val_loss is not None else None,
                "learning_rate": learning_rate,
            }
        )

    def should_early_stop(self, patience: int = 2) -> bool:
        vals = [h["val_loss"] for h in self.history if h["val_loss"] is not None]
        if len(vals) <= patience:
            return False
        best_idx = vals.index(min(vals))
        return (len(vals) - 1 - best_idx) >= patience
