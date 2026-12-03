"""Plackett-Luce listwise sampling for the reranking policy."""

from __future__ import annotations

import math
import random
from typing import Callable, Hashable, Mapping, Sequence

from .joint_grpo import PolicyAction


class ListwiseRankingPolicy:
    """Sample an ordered document list from arbitrary candidate scores.

    The policy is autoregressive over positions: after selecting a document,
    it is removed from the choice set. This provides the ranking log-probability
    required by the joint GRPO trainer while keeping model scoring injectable.
    """

    def __init__(self, *, temperature: float = 1.0, seed: int | None = None) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self._rng = random.Random(seed)

    def sample(
        self,
        candidates: Sequence[Hashable],
        scores: Mapping[Hashable, float],
        *,
        top_k: int,
        reference_scores: Mapping[Hashable, float] | None = None,
    ) -> PolicyAction:
        """Sample up to ``top_k`` unique candidates and return policy logs."""

        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        available = list(dict.fromkeys(candidates))
        if not available:
            raise ValueError("candidates must not be empty")
        selected: list[Hashable] = []
        behavior_log_prob = 0.0
        reference_log_prob = 0.0
        reference_scores = reference_scores or scores
        for _ in range(min(top_k, len(available))):
            choice_set = list(available)
            probabilities = _softmax([float(scores[item]) for item in choice_set], self.temperature)
            index = _sample_index(probabilities, self._rng)
            item = choice_set[index]
            selected.append(item)
            behavior_log_prob += math.log(max(probabilities[index], 1e-300))
            ref_probs = _softmax([float(reference_scores[value]) for value in choice_set], self.temperature)
            reference_log_prob += math.log(max(ref_probs[index], 1e-300))
            available.remove(item)
        return PolicyAction(tuple(selected), behavior_log_prob, reference_log_prob)

    def log_prob(
        self,
        ranking: Sequence[Hashable],
        candidates: Sequence[Hashable],
        scores: Mapping[Hashable, float],
    ) -> float:
        """Evaluate a ranking sequence under the current Plackett-Luce policy."""

        available = list(dict.fromkeys(candidates))
        total = 0.0
        for item in ranking:
            if item not in available:
                raise ValueError("ranking must contain unique candidates")
            probabilities = _softmax([float(scores[value]) for value in available], self.temperature)
            total += math.log(max(probabilities[available.index(item)], 1e-300))
            available.remove(item)
        return total

    def sample_conditional(
        self,
        candidates: Sequence[Hashable],
        score_fn: Callable[[Sequence[Hashable]], Mapping[Hashable, float]],
        reference_score_fn: Callable[[Sequence[Hashable]], Mapping[Hashable, float]],
        *,
        top_k: int,
    ) -> PolicyAction:
        """Sample with scores conditioned on the already selected prefix."""

        available = list(dict.fromkeys(candidates))
        if top_k < 1 or not available:
            raise ValueError("top_k must be >= 1 and candidates must not be empty")
        selected: list[Hashable] = []
        behavior_log_prob = 0.0
        reference_log_prob = 0.0
        for _ in range(min(top_k, len(available))):
            choice_set = list(available)
            scores = score_fn(tuple(selected))
            probabilities = _softmax([float(scores[item]) for item in choice_set], self.temperature)
            index = _sample_index(probabilities, self._rng)
            item = choice_set[index]
            reference_scores = reference_score_fn(tuple(selected))
            reference_probabilities = _softmax(
                [float(reference_scores[value]) for value in choice_set], self.temperature
            )
            selected.append(item)
            available.remove(item)
            behavior_log_prob += math.log(max(probabilities[index], 1e-300))
            reference_log_prob += math.log(max(reference_probabilities[index], 1e-300))
        return PolicyAction(tuple(selected), behavior_log_prob, reference_log_prob)

    def log_prob_conditional(
        self,
        ranking: Sequence[Hashable],
        candidates: Sequence[Hashable],
        score_fn: Callable[[Sequence[Hashable]], Mapping[Hashable, float]],
    ) -> float:
        """Evaluate a prefix-conditioned ranking action."""

        available = list(dict.fromkeys(candidates))
        selected: list[Hashable] = []
        total = 0.0
        for item in ranking:
            if item not in available:
                raise ValueError("ranking must contain unique candidates")
            scores = score_fn(tuple(selected))
            probabilities = _softmax([float(scores[value]) for value in available], self.temperature)
            total += math.log(max(probabilities[available.index(item)], 1e-300))
            available.remove(item)
            selected.append(item)
        return total


def _softmax(values: Sequence[float], temperature: float) -> list[float]:
    scaled = [value / temperature for value in values]
    maximum = max(scaled)
    exponentials = [math.exp(value - maximum) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _sample_index(probabilities: Sequence[float], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative:
            return index
    return len(probabilities) - 1
