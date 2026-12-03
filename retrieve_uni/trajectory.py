"""Typed data contract for a Retrieve-Uni retrieval trajectory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrieveUniTrajectory:
    """The state/action trace shared by the rewriting and ranking policies.

    ``candidate_doc_ids`` is the state produced by the fixed retriever after
    rewriting. ``ranked_doc_ids`` is the ordered evidence list exposed to the
    fixed answer generator. Keeping both lists makes it possible to diagnose
    candidate-space misses separately from reranking errors.
    """

    query: str
    rewrites: tuple[str, ...] = ()
    candidate_doc_ids: tuple[str, ...] = ()
    ranked_doc_ids: tuple[str, ...] = ()
    answer: str = ""
    gold_answer: str = ""
    reward: float | None = None
    reward_components: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: dict[str, Any]) -> "RetrieveUniTrajectory":
        """Build a trajectory from either a rollout JSON row or a test fixture."""

        rewrites = row.get("rewrites", row.get("rewrite", []))
        if isinstance(rewrites, str):
            rewrites = [rewrites]
        candidates = row.get("candidate_doc_ids", row.get("retrieved_doc_ids", []))
        ranked = row.get("ranked_doc_ids", row.get("reranked_doc_ids", []))
        reward = row.get("reward")
        reward_components = reward if isinstance(reward, dict) else {}
        scalar_reward = row.get("total_reward")
        if scalar_reward is None and isinstance(reward, (int, float)):
            scalar_reward = reward
        return cls(
            query=str(row.get("query", "")),
            rewrites=tuple(str(value) for value in rewrites or []),
            candidate_doc_ids=tuple(str(value) for value in candidates or []),
            ranked_doc_ids=tuple(str(value) for value in ranked or []),
            answer=str(row.get("answer", row.get("predicted_answer", ""))),
            gold_answer=str(row.get("gold_answer", "")),
            reward=float(scalar_reward) if scalar_reward is not None else None,
            reward_components={str(k): float(v) for k, v in reward_components.items() if _is_number(v)},
            metadata={str(k): v for k, v in row.items() if k not in _KNOWN_FIELDS},
        )


_KNOWN_FIELDS = {
    "query",
    "rewrites",
    "rewrite",
    "candidate_doc_ids",
    "retrieved_doc_ids",
    "ranked_doc_ids",
    "reranked_doc_ids",
    "answer",
    "predicted_answer",
    "gold_answer",
    "reward",
    "total_reward",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
