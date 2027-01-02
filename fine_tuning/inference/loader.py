"""Process-singleton local model loader (avoids reloading model on every request)."""

from __future__ import annotations

import threading

from fine_tuning.config import DATA_DIR
from fine_tuning.datasets.generate_synthetic import generate_and_save_splits
from fine_tuning.datasets.validate_dataset import load_jsonl
from fine_tuning.schemas import SupportExample
from fine_tuning.training.baseline import TinyCentroidBaseline

_LOCK = threading.Lock()
_CACHED_MODEL: TinyCentroidBaseline | None = None


def get_local_baseline_model() -> TinyCentroidBaseline:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL
    with _LOCK:
        if _CACHED_MODEL is None:
            if not (DATA_DIR / "train.jsonl").exists():
                generate_and_save_splits(DATA_DIR)
            train = [SupportExample.model_validate(r) for r in load_jsonl(DATA_DIR / "train.jsonl")]
            mdl = TinyCentroidBaseline()
            mdl.fit(train)
            _CACHED_MODEL = mdl
    return _CACHED_MODEL
