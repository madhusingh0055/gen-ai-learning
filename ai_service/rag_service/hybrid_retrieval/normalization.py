"""Score normalization helpers for combining heterogeneous retriever scales.

Key concepts for learning:
- Why normalize scores?
  - BM25 scores are unbounded (>= 0), while cosine similarity lies in [-1, 1].
  - Adding raw scores directly lets the larger-scale retriever dominate.
- Min-max normalization: `(s - min) / (max - min)` -> maps to `[0, 1]`.
  - Pros: intuitive bounds, zero contribution cleanly represents missing docs.
  - Cons: sensitive to extreme outlier scores; shifts distribution on small sets.
- Z-score normalization: `(s - mean) / std` -> centers at 0 with unit variance.
  - Pros: less distorted by single extreme outliers in larger lists.
  - Cons: produces negative values and can exceed [0, 1].
- L2 normalization: `s / sqrt(sum(s^2))` -> unit vector length.
  - Pros: preserves relative ratios without shifting zero.
  - Cons: shrinks scores when many candidates exist.
- IMPORTANT: Normalized scores are NOT calibrated probabilities!
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def min_max_normalize(scores: Sequence[float]) -> list[float]:
    """Scale scores into [0, 1]. Identical non-empty scores map to 1.0."""
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    span = hi - lo
    if span == 0.0:
        # All scores are identical (zero range): treat non-zero ties equally at 1.0,
        # or 0.0 when every score is zero.
        return [1.0 if s != 0.0 else 0.0 for s in scores]
    return [(s - lo) / span for s in scores]


def z_score_normalize(scores: Sequence[float]) -> list[float]:
    """Standardize scores to mean 0 and std 1. Zero variance maps to 0.0."""
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = math.sqrt(variance)
    if std == 0.0:
        return [0.0 for _ in scores]
    return [(s - mean) / std for s in scores]


def l2_normalize(scores: Sequence[float]) -> list[float]:
    """Divide scores by the L2 norm. Zero vectors return all 0.0."""
    if not scores:
        return []
    norm = math.sqrt(sum(s * s for s in scores))
    if norm == 0.0:
        return [0.0 for _ in scores]
    return [s / norm for s in scores]


def normalize_scores(scores: Sequence[float], method: str = "min_max") -> list[float]:
    """Dispatch normalization by name ('min_max', 'z_score', or 'l2')."""
    if method == "min_max":
        return min_max_normalize(scores)
    if method == "z_score":
        return z_score_normalize(scores)
    if method == "l2":
        return l2_normalize(scores)
    raise ValueError(
        f"Unsupported normalization method: '{method}'. Use 'min_max', 'z_score', or 'l2'."
    )
