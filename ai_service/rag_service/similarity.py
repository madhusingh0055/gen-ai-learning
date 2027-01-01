"""Similarity metrics implemented in both native Python and NumPy.

Key concepts for learning:
- Dense vectors & vector dimensions:
  - Every embedding from the same model has the exact same number of floats
    (dimensions, `d`), e.g. 1024. Comparing vectors requires matching `d`.
- Dot product: `sum(a[i] * b[i])`
  - Fast measure of directional alignment AND vector length.
  - For **unit-normalized** vectors, dot product equals cosine similarity.
- Vector normalization: `v / ||v||`
  - Scales a vector to magnitude `1.0` while preserving its direction.
- Cosine similarity: `dot(a, b) / (||a|| * ||b||)`
  - Measures the angle between two vectors: `1.0` = identical direction,
    `0.0` = orthogonal (unrelated), `-1.0` = opposite.
  - Ideal for text embeddings because it ignores document length magnitude.
- Euclidean distance: `sqrt(sum((a[i] - b[i])^2))`
  - Straight-line distance in vector space: `0.0` = identical, larger = farther.
  - Sort **ascending** for Euclidean distance, **descending** for cosine/dot.
- Complexity:
  - Each metric runs in O(d) time for two d-dimensional vectors.
  - NumPy vectorizes the loop in C, making batch/search far faster than Python.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _validate_pair(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Vectors cannot be empty.")
    if len(a) != len(b):
        raise ValueError(
            f"Vector dimension mismatch: {len(a)} != {len(b)}."
        )


# ---------------------------------------------------------------------------
# 1. Native Python implementations (for learning how the math works)
# ---------------------------------------------------------------------------
def dot_product_python(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product in pure Python."""
    _validate_pair(a, b)
    return float(sum(x * y for x, y in zip(a, b)))


def vector_magnitude_python(vector: Sequence[float]) -> float:
    """Compute L2 norm (Euclidean length) in pure Python."""
    if len(vector) == 0:
        raise ValueError("Vector cannot be empty.")
    return math.sqrt(sum(x * x for x in vector))


def normalize_vector_python(vector: Sequence[float]) -> list[float]:
    """Scale vector to unit length in pure Python. Rejects zero vectors."""
    magnitude = vector_magnitude_python(vector)
    if magnitude == 0.0:
        raise ValueError("Cannot normalize a zero vector.")
    return [x / magnitude for x in vector]


def cosine_similarity_python(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in pure Python."""
    _validate_pair(a, b)
    mag_a = vector_magnitude_python(a)
    mag_b = vector_magnitude_python(b)
    if mag_a == 0.0 or mag_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    return dot_product_python(a, b) / (mag_a * mag_b)


def euclidean_distance_python(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Euclidean (L2) distance in pure Python."""
    _validate_pair(a, b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------------------
# 2. NumPy implementations (vectorized, fast, used by semantic search)
# ---------------------------------------------------------------------------
def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product using NumPy."""
    _validate_pair(a, b)
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    return float(np.dot(arr_a, arr_b))


def vector_magnitude(vector: Sequence[float]) -> float:
    """Compute L2 norm (magnitude) using NumPy."""
    if len(vector) == 0:
        raise ValueError("Vector cannot be empty.")
    arr = np.asarray(vector, dtype=np.float64)
    return float(np.linalg.norm(arr))


def normalize_vector(vector: Sequence[float]) -> list[float]:
    """Return a unit-normalized vector using NumPy. Rejects zero vectors."""
    if len(vector) == 0:
        raise ValueError("Vector cannot be empty.")
    arr = np.asarray(vector, dtype=np.float64)
    magnitude = float(np.linalg.norm(arr))
    if magnitude == 0.0:
        raise ValueError("Cannot normalize a zero vector.")
    return (arr / magnitude).tolist()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity using NumPy."""
    _validate_pair(a, b)
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mag_a = float(np.linalg.norm(arr_a))
    mag_b = float(np.linalg.norm(arr_b))
    if mag_a == 0.0 or mag_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    return float(np.dot(arr_a, arr_b) / (mag_a * mag_b))


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Euclidean (L2) distance using NumPy."""
    _validate_pair(a, b)
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(arr_a - arr_b))
