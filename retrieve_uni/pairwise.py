"""Appendix Stage 2 pairwise reranker objective."""

from __future__ import annotations

import math
from typing import Iterable


def pairwise_logistic_loss(positive_score: float, negative_score: float, *, margin: float = 0.1) -> float:
    """``softplus(m - (s+ - s-))`` from Appendix A."""

    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    value = float(margin) - (float(positive_score) - float(negative_score))
    return math.log1p(math.exp(-abs(value))) + max(value, 0.0)


def mean_pairwise_logistic_loss(pairs: Iterable[tuple[float, float]], *, margin: float = 0.1) -> float:
    values = [pairwise_logistic_loss(positive, negative, margin=margin) for positive, negative in pairs]
    return sum(values) / len(values) if values else 0.0
