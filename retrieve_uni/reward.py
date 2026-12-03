"""Answer-aware reward primitives from Retrieve-Uni Eq. (18)-(22)."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import math
import re
from typing import Iterable, Sequence


@dataclass(frozen=True)
class AnswerAwareReward:
    """Reward components, with a positive redundancy magnitude.

    The paper writes redundancy as a negative penalty. This API stores the
    non-negative magnitude and subtracts it when composing the scalar reward,
    which is less error-prone for callers and matches the existing project
    convention in ``src.rewards.compose``.
    """

    accuracy: float
    information_gain: float
    redundancy: float
    total: float


def char_f1(prediction: str, gold_answer: str) -> float:
    """Self-contained character F1 used by the strict reward."""

    pred_chars = list(re.sub(r"\s+", "", str(prediction).strip().lower()))
    gold_chars = list(re.sub(r"\s+", "", str(gold_answer).strip().lower()))
    if not pred_chars or not gold_chars:
        return float(pred_chars == gold_chars)
    overlap = sum((Counter(pred_chars) & Counter(gold_chars)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_chars)
    recall = overlap / len(gold_chars)
    return 2 * precision * recall / (precision + recall)


def answer_aware_reward(
    *,
    prediction: str,
    gold_answer: str,
    evidence_probability: float,
    no_evidence_probability: float,
    document_similarities: Sequence[Sequence[float]] = (),
    accuracy_weight: float = 0.6,
    information_gain_weight: float = 0.4,
    penalty_weight: float = 1.0,
    evidence_texts: Sequence[str] = (),
    accuracy_mode: str = "answer_f1",
    evidence_token_log_probs: Sequence[float] = (),
    no_evidence_token_log_probs: Sequence[float] = (),
    token_top_k: int = 3,
    token_weight: float = 1.0,
    rank_decay: float = 1.0,
) -> AnswerAwareReward:
    """Compute the paper's answer, information-gain, and redundancy reward.

    ``evidence_probability`` and ``no_evidence_probability`` are the fixed
    reader/generator probabilities assigned to the gold answer. Similarities
    are expected to be a square matrix for the selected evidence list; only
    previously selected documents are considered for each new document.
    """

    if not 0.0 <= accuracy_weight <= 1.0:
        raise ValueError("accuracy_weight must be in [0, 1]")
    if not 0.0 <= information_gain_weight <= 1.0:
        raise ValueError("information_gain_weight must be in [0, 1]")
    if accuracy_mode == "retrieval_jaccard" and evidence_texts:
        accuracy = retrieval_answer_jaccard(evidence_texts, gold_answer)
    elif accuracy_mode == "answer_f1":
        accuracy = char_f1(prediction, gold_answer)
    else:
        raise ValueError("accuracy_mode must be answer_f1 or retrieval_jaccard")
    if evidence_token_log_probs and no_evidence_token_log_probs:
        information_gain = weighted_probability(
            evidence_token_log_probs, top_k=token_top_k, first_token_weight=token_weight
        ) - weighted_probability(
            no_evidence_token_log_probs, top_k=token_top_k, first_token_weight=token_weight
        )
    else:
        information_gain = float(evidence_probability) - float(no_evidence_probability)
    redundancy = redundancy_penalty(document_similarities, rank_decay=rank_decay)
    total = (
        accuracy_weight * accuracy
        + information_gain_weight * information_gain
        - penalty_weight * redundancy
    )
    return AnswerAwareReward(accuracy, information_gain, redundancy, total)


def retrieval_answer_jaccard(evidence_texts: Sequence[str], gold_answer: str) -> float:
    """Maximum token/character Jaccard between evidence and the gold answer."""

    gold = set(_reward_tokens(gold_answer))
    if not gold:
        return 0.0
    scores = []
    for text in evidence_texts:
        tokens = set(_reward_tokens(text))
        union = tokens | gold
        scores.append(len(tokens & gold) / len(union) if union else 0.0)
    return max(scores, default=0.0)


def weighted_probability(log_probs: Sequence[float], *, top_k: int = 3, first_token_weight: float = 1.0) -> float:
    """Convert token log-probs to a prefix-weighted answer probability."""

    if top_k < 1 or first_token_weight <= 0.0:
        raise ValueError("top_k must be >= 1 and first_token_weight must be positive")
    values = [float(value) for value in log_probs]
    if not values:
        return 0.0
    weights = [first_token_weight if index < top_k else 1.0 for index in range(len(values))]
    log_probability = sum(weight * value for weight, value in zip(weights, values)) / sum(weights)
    return math.exp(max(-50.0, min(0.0, log_probability)))


def redundancy_penalty(similarities: Sequence[Sequence[float]], *, rank_decay: float = 1.0) -> float:
    """Return rank-decayed ``1/M * sum_i max_j sim(d_i, d_j)`` for ``i >= 2``."""

    size = len(similarities)
    if size <= 1:
        return 0.0
    if not 0.0 < rank_decay <= 1.0:
        raise ValueError("rank_decay must be in (0, 1]")
    maxima: list[float] = []
    for index, row in enumerate(similarities):
        if len(row) < index:
            raise ValueError("similarity matrix rows must contain prior-document entries")
        if index == 0:
            continue
        maxima.append((rank_decay**index) * max((float(value) for value in row[:index]), default=0.0))
    return sum(maxima) / size


def _reward_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", str(text).lower())


def retrieval_metrics_reward(
    *,
    ranked_doc_ids: list[str],
    evidence_doc_ids: Iterable[str],
    prediction: str,
    gold_answer: str,
) -> AnswerAwareReward:
    """Small adapter for the current project's deterministic rollout rows.

    This is intentionally a diagnostic fallback: retrieval metrics do not
    replace generator likelihood-based information gain from the paper.
    """

    evidence = set(evidence_doc_ids)
    hit = float(any(doc_id in evidence for doc_id in ranked_doc_ids[:5]))
    return answer_aware_reward(
        prediction=prediction,
        gold_answer=gold_answer,
        evidence_probability=hit,
        no_evidence_probability=0.0,
        accuracy_weight=0.6,
        information_gain_weight=0.4,
    )
