"""Model-agnostic policy adapters for the strict rollout environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, Union

from .environment import RetrievedDocument
from .joint_grpo import PolicyAction
from .listwise import ListwiseRankingPolicy


RewriteValue = Union[Sequence[str], str]
RewriteSampler = Callable[[str, Any], tuple[RewriteValue, float, float]]
RewriteLogProb = Callable[[str, Any, RewriteValue], float]


@dataclass
class CallableRewritePolicy:
    """Adapter for an autoregressive rewriter implementation.

    The sampler must return ``(rewrite(s), behavior_log_prob,
    reference_log_prob)``. The log-prob callback evaluates the current policy
    and is used by the GRPO trainer's ``current_log_prob`` callback.
    """

    sampler: RewriteSampler
    log_prob_fn: RewriteLogProb

    def sample(self, query: str, context: Any) -> PolicyAction:
        rewrites, behavior_log_prob, reference_log_prob = self.sampler(query, context)
        return PolicyAction(rewrites, float(behavior_log_prob), float(reference_log_prob))

    def log_prob(self, query: str, context: Any, rewrites: RewriteValue) -> float:
        return float(self.log_prob_fn(query, context, rewrites))


@dataclass
class ScoredListwisePolicy:
    """Use a trainable scorer as an autoregressive listwise policy."""

    score_fn: Callable[[str, Any, Sequence[str], Sequence[RetrievedDocument]], Mapping[str, float]]
    reference_score_fn: Callable[[str, Any, Sequence[str], Sequence[RetrievedDocument]], Mapping[str, float]]
    sampler: ListwiseRankingPolicy

    def sample(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        *,
        top_k: int,
    ) -> PolicyAction:
        scores = self.score_fn(query, context, rewrites, candidates)
        reference_scores = self.reference_score_fn(query, context, rewrites, candidates)
        return self.sampler.sample(
            [document.doc_id for document in candidates],
            scores,
            top_k=top_k,
            reference_scores=reference_scores,
        )

    def log_prob(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
    ) -> float:
        scores = self.score_fn(query, context, rewrites, candidates)
        return self.sampler.log_prob(
            ranking,
            [document.doc_id for document in candidates],
            scores,
        )


@dataclass
class ConditionalScoredListwisePolicy:
    """Listwise policy whose score model sees the selected prefix."""

    score_fn: Callable[
        [str, Any, Sequence[str], Sequence[RetrievedDocument], Sequence[str]], Mapping[str, float]
    ]
    reference_score_fn: Callable[
        [str, Any, Sequence[str], Sequence[RetrievedDocument], Sequence[str]], Mapping[str, float]
    ]
    sampler: ListwiseRankingPolicy

    def sample(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        *,
        top_k: int,
    ) -> PolicyAction:
        candidate_ids = [document.doc_id for document in candidates]
        return self.sampler.sample_conditional(
            candidate_ids,
            lambda selected: self.score_fn(query, context, rewrites, candidates, tuple(str(x) for x in selected)),
            lambda selected: self.reference_score_fn(
                query, context, rewrites, candidates, tuple(str(x) for x in selected)
            ),
            top_k=top_k,
        )

    def log_prob(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
    ) -> float:
        candidate_ids = [document.doc_id for document in candidates]
        return self.sampler.log_prob_conditional(
            ranking,
            candidate_ids,
            lambda selected: self.score_fn(query, context, rewrites, candidates, tuple(str(x) for x in selected)),
        )


def current_joint_log_prob(rewriter: CallableRewritePolicy, reranker: ScoredListwisePolicy, rollout: Any) -> tuple[float, float]:
    """Evaluate both current policies for a :class:`JointRollout`.

    This helper intentionally depends only on the policy protocols exposed by
    this package; model-specific adapters can provide the two policy objects.
    """

    query = rollout.trajectory.query
    rewrites = rollout.trajectory.rewrites
    rewrite_log_prob = rewriter.log_prob(query, rollout.context, rewrites)
    ranking_log_prob = reranker.log_prob(
        query,
        rollout.context,
        rewrites,
        rollout.candidates,
        rollout.trajectory.ranked_doc_ids,
    )
    return rewrite_log_prob, ranking_log_prob
