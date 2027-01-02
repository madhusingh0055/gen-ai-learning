"""Dataset generation, validation, duplicate detection & split-leakage tests."""

from __future__ import annotations

from fine_tuning.datasets.format_chat import format_chat_example
from fine_tuning.datasets.generate_synthetic import generate_examples
from fine_tuning.datasets.split_dataset import split_by_template_group
from fine_tuning.datasets.validate_dataset import validate_dataset


def test_dataset_generation_and_leakage_free_split() -> None:
    examples = generate_examples(seed=42)
    train, val, test = split_by_template_group(examples, seed=42)
    report = validate_dataset(train, val, test)

    assert report["valid"] is True
    assert report["duplicate_count"] == 0
    assert report["leaked_groups"] == []
    assert len(train) > 0 and len(val) > 0 and len(test) > 0

    chat = format_chat_example(train[0])
    assert len(chat["messages"]) == 3
    assert chat["messages"][2]["role"] == "assistant"


def test_validator_catches_duplicates_and_split_leakage() -> None:
    examples = generate_examples(seed=42)
    dup = examples[0].model_copy(update={"example_id": "dup_1"})
    rep = validate_dataset([examples[0]], [dup], [])
    assert rep["valid"] is False
    assert rep["duplicate_count"] == 1
    assert examples[0].template_group in rep["leaked_groups"]
