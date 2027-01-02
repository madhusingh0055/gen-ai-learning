"""Leakage-free dataset splitting grouped by template_group."""

from __future__ import annotations

import random

from fine_tuning.schemas import SupportExample


def split_by_template_group(
    examples: list[SupportExample],
    *,
    seed: int = 42,
) -> tuple[list[SupportExample], list[SupportExample], list[SupportExample]]:
    """Keep every template_group wholly inside one split (stratified per category)."""
    rng = random.Random(seed)
    by_cat_groups: dict[str, list[str]] = {}
    for ex in examples:
        groups = by_cat_groups.setdefault(ex.category, [])
        if ex.template_group not in groups:
            groups.append(ex.template_group)

    train_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()

    for cat, groups in sorted(by_cat_groups.items()):
        shuffled = list(groups)
        rng.shuffle(shuffled)
        if len(shuffled) >= 3:
            train_groups.add(shuffled[0])
            val_groups.add(shuffled[1])
            test_groups.add(shuffled[2])
            for g in shuffled[3:]:
                train_groups.add(g)
        elif len(shuffled) == 2:
            train_groups.add(shuffled[0])
            test_groups.add(shuffled[1])
        else:
            train_groups.add(shuffled[0])

    train = [e for e in examples if e.template_group in train_groups]
    val = [e for e in examples if e.template_group in val_groups]
    test = [e for e in examples if e.template_group in test_groups]
    return train, val, test
