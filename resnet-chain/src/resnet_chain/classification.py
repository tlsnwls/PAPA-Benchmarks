"""Pure postprocessing functions kept separate for simple unit testing."""

from __future__ import annotations

import math


def top_k_softmax(
    logits: list[float], labels: list[str], top_k: int
) -> list[dict[str, int | float | str]]:
    if len(logits) != 1000:
        raise ValueError("expected exactly 1000 logits")
    if len(labels) != 1000:
        raise ValueError("expected exactly 1000 labels")
    if not 1 <= top_k <= 1000:
        raise ValueError("top_k must be between 1 and 1000")
    if not all(math.isfinite(value) for value in logits):
        raise ValueError("logits must be finite")

    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    denominator = sum(exponentials)
    indices = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:top_k]
    return [
        {
            "index": index,
            "label": labels[index],
            "score": exponentials[index] / denominator,
        }
        for index in indices
    ]

