"""Numerically stable, framework-independent GRPO calculations."""

from __future__ import annotations

import math
from typing import Iterable


def group_relative_advantages(rewards: Iterable[float], epsilon: float = 1e-8) -> list[float]:
    """Normalize rewards within one query's trajectory group (paper Eq. 24)."""

    values = [float(value) for value in rewards]
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    return [(value - mean) / (std + epsilon) for value in values]


def joint_clipped_objective(
    rewriter_log_ratios: Iterable[float],
    reranker_log_ratios: Iterable[float],
    advantages: Iterable[float],
    *,
    clip_epsilon: float = 0.2,
) -> list[float]:
    """Return per-trajectory clipped objectives for the joint policy (Eq. 30).

    Inputs are log importance ratios for the two policies. The multiplication
    is performed in log space and only exponentiated after combining them.
    """

    if not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be in (0, 1)")
    rewriter = list(rewriter_log_ratios)
    reranker = list(reranker_log_ratios)
    values = list(advantages)
    if not (len(rewriter) == len(reranker) == len(values)):
        raise ValueError("all inputs must have the same length")
    result: list[float] = []
    for left, right, advantage in zip(rewriter, reranker, values):
        ratio = math.exp(float(left) + float(right))
        clipped_ratio = min(1.0 + clip_epsilon, max(1.0 - clip_epsilon, ratio))
        result.append(min(ratio * float(advantage), clipped_ratio * float(advantage)))
    return result


def sampled_kl(new_log_prob: float, reference_log_prob: float) -> float:
    """Estimate KL for one sampled action against a frozen reference policy.

    This is the non-negative sampled estimator ``exp(log pi_ref - log pi) -
    (log pi_ref - log pi) - 1``. It is stable around zero and only requires
    the action log-probabilities exposed by a policy adapter.
    """

    log_ratio = float(reference_log_prob) - float(new_log_prob)
    if log_ratio > 50.0:
        # Avoid overflow while preserving the direction of the penalty.
        return math.exp(50.0) - log_ratio - 1.0
    return math.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    objectives: Iterable[float],
    kl_values: Iterable[float],
    *,
    kl_beta: float = 0.03,
) -> float:
    """Convert maximization objectives into the minimization loss used by adapters."""

    if kl_beta < 0.0:
        raise ValueError("kl_beta must be non-negative")
    policy_values = list(objectives)
    penalties = list(kl_values)
    if len(policy_values) != len(penalties):
        raise ValueError("objectives and kl_values must have the same length")
    if not policy_values:
        return 0.0
    return -sum(policy_values) / len(policy_values) + kl_beta * sum(penalties) / len(penalties)
