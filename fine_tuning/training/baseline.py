"""CPU-compatible educational baseline classifier (pure Python token-overlap centroid)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from fine_tuning.schemas import ClassificationLabel, SupportExample

_WORD_RE = re.compile(r"[a-z0-9_-]{2,}")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


class TinyCentroidBaseline:
    """Zero-dependency local baseline so CPU machines can run real train/eval metrics."""

    def __init__(self) -> None:
        self._cat_vectors: dict[str, dict[str, float]] = {}
        self._cat_priors: dict[str, dict[str, str]] = {}
        self._human_keywords: set[str] = {"unauthorized", "hacked", "breach", "chargeback", "legal", "manager", "escalate", "refused"}

    def fit(self, train_examples: list[SupportExample]) -> dict[str, Any]:
        counts: dict[str, Counter[str]] = {}
        prio_votes: dict[str, Counter[str]] = {}
        for ex in train_examples:
            c = counts.setdefault(ex.category, Counter())
            c.update(_tokenize(ex.text))
            prio_votes.setdefault(ex.category, Counter())[ex.priority] += 1

        self._cat_vectors = {}
        self._cat_priors = {}
        for cat, ctr in counts.items():
            norm = math.sqrt(sum(v * v for v in ctr.values())) or 1.0
            self._cat_vectors[cat] = {k: v / norm for k, v in ctr.items()}
            self._cat_priors[cat] = {"priority": prio_votes[cat].most_common(1)[0][0]}
        return {"trained_examples": len(train_examples), "categories": sorted(self._cat_vectors.keys())}

    def predict(self, text: str) -> ClassificationLabel:
        tokens = _tokenize(text)
        t_ctr = Counter(tokens)
        t_norm = math.sqrt(sum(v * v for v in t_ctr.values())) or 1.0

        best_cat = "general"
        best_score = -1.0
        for cat, vec in self._cat_vectors.items():
            score = sum((v / t_norm) * vec.get(k, 0.0) for k, v in t_ctr.items())
            if score > best_score:
                best_score = score
                best_cat = cat

        lower_set = set(tokens)
        req_human = bool(lower_set & self._human_keywords)
        if req_human or any(k in lower_set for k in ("twice", "2x", "urgent", "crashing", "err-500", "asap", "twce")):
            prio = "high"
        else:
            prio = self._cat_priors.get(best_cat, {}).get("priority", "low")
        return ClassificationLabel(category=best_cat, priority=prio, requires_human=req_human)  # type: ignore[arg-type]
