from __future__ import annotations

import random
from typing import Sequence

from adaptlm.data.cleaning import normalize_text
from adaptlm.data.schema import Example


def split_examples(
    examples: Sequence[Example],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[Example]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1")
    items = list(examples)
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = items[:n_train]
    val = items[n_train : n_train + n_val]
    test = items[n_train + n_val :]
    return {"train": train, "validation": val, "test": test}


def detect_leakage(train: Sequence[Example], test: Sequence[Example]) -> list[dict[str, str]]:

    train_pairs = {normalize_text(x.input) + "||" + normalize_text(x.target) for x in train}
    train_inputs = {normalize_text(x.input) for x in train}
    leaks = []
    for ex in test:
        pair = normalize_text(ex.input) + "||" + normalize_text(ex.target)
        inp = normalize_text(ex.input)
        if pair in train_pairs:
            leaks.append({"example_id": ex.example_id, "type": "exact_pair_leakage"})
        elif inp in train_inputs:
            leaks.append({"example_id": ex.example_id, "type": "input_overlap"})
    return leaks
