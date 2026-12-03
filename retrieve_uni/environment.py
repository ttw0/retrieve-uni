"""Strict end-to-end Retrieve-Uni rollout environment.

The retriever and reader are environment components: they are queried during
rollout but never updated by :class:`retrieve_uni.joint_grpo.JointGRPOTrainer`.
Only the rewrite and listwise ranking policies provide actions and log-probs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from .joint_grpo import GroupSampler, JointRollout, PolicyAction
from .reward import AnswerAwareReward, answer_aware_reward
from .trajectory import RetrieveUniTrajectory


@dataclass(frozen=True)
class RetrievedDocument:
    doc_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReaderOutput:
    """Reader answer plus probability assigned to the gold answer."""

    answer: str
    gold_probability: float
    gold_token_log_probs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.gold_probability) <= 1.0:
            raise ValueError("gold_probability must be in [0, 1]")


class RewritePolicy(Protocol):
    def sample(self, query: str, context: Any) -> PolicyAction:
        """Sample rewrite action and return behavior/reference log-probs."""


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
    ) -> Sequence[RetrievedDocument]:
        """Return a fixed candidate pool for the rewrite action."""


class RankingPolicy(Protocol):
    def sample(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        *,
        top_k: int,
    ) -> PolicyAction:
        """Sample an ordered document action from the candidate pool."""

    def log_prob(
        self,
        query: str,
        context: Any,
        rewrites: Sequence[str],
        candidates: Sequence[RetrievedDocument],
        ranking: Sequence[str],
    ) -> float:
        """Evaluate a ranking action under current parameters."""


class Reader(Protocol):
    def answer(
        self,
        query: str,
        context: Any,
        documents: Sequence[RetrievedDocument],
        gold_answer: str,
    ) -> ReaderOutput:
        """Generate an answer and expose P_G(y* | q,c,d)."""


@dataclass
class CallableReader:
    """Adapter for a fixed reader and a gold-answer probability scorer."""

    answer_fn: Callable[[str, Any, Sequence[RetrievedDocument]], str]
    probability_fn: Callable[[str, Any, Sequence[RetrievedDocument], str], float]

    def answer(
        self,
        query: str,
        context: Any,
        documents: Sequence[RetrievedDocument],
        gold_answer: str,
    ) -> ReaderOutput:
        return ReaderOutput(
            answer=self.answer_fn(query, context, documents),
            gold_probability=self.probability_fn(query, context, documents, gold_answer),
        )


class DocumentSimilarity(Protocol):
    def __call__(self, documents: Sequence[RetrievedDocument]) -> Sequence[Sequence[float]]:
        """Return cosine similarities for the selected evidence list."""


@dataclass(frozen=True)
class RewardConfig:
    accuracy_weight: float = 0.6
    information_gain_weight: float = 0.4
    penalty_weight: float = 1.0
    accuracy_mode: str = "retrieval_jaccard"
    token_top_k: int = 3
    token_weight: float = 1.0
    rank_decay: float = 1.0


class RetrieveUniEnvironment:
    """Sample complete on-policy groups for a fixed retriever and reader."""

    def __init__(
        self,
        *,
        rewriter: RewritePolicy,
        retriever: Retriever,
        reranker: RankingPolicy,
        reader: Reader,
        similarity: DocumentSimilarity,
        candidate_top_k: int = 100,
        top_k: int = 5,
        reward_config: RewardConfig | None = None,
    ) -> None:
        if candidate_top_k < 1 or top_k < 1:
            raise ValueError("candidate_top_k and top_k must be >= 1")
        if top_k > candidate_top_k:
            raise ValueError("top_k cannot exceed candidate_top_k")
        self.rewriter = rewriter
        self.retriever = retriever
        self.reranker = reranker
        self.reader = reader
        self.similarity = similarity
        self.candidate_top_k = candidate_top_k
        self.top_k = top_k
        self.reward_config = reward_config or RewardConfig()

    def sample_group(
        self,
        query: str,
        context: Any,
        gold_answer: str,
        group_size: int,
    ) -> list[JointRollout]:
        """Sample G complete trajectories for one query.

        The no-evidence reader probability is computed once per query and
        reused as the baseline in Eq. (20), while each trajectory gets its own
        rewritten candidate space, ranking action, answer, and reward.
        """

        if group_size < 2:
            raise ValueError("group_size must be >= 2")
        baseline_output = self.reader.answer(query, context, (), gold_answer)
        baseline = baseline_output.gold_probability
        rollouts: list[JointRollout] = []
        for _ in range(group_size):
            rewrite_action = self.rewriter.sample(query, context)
            rewrites = _normalize_rewrites(rewrite_action.value)
            candidates = _dedupe_documents(self.retriever.retrieve(query, context, rewrites))[: self.candidate_top_k]
            if not candidates:
                raise ValueError("retriever returned an empty candidate pool")
            ranking_action = self.reranker.sample(
                query,
                context,
                rewrites,
                candidates,
                top_k=min(self.top_k, len(candidates)),
            )
            ranked_ids = tuple(str(value) for value in ranking_action.value)
            docs_by_id = {document.doc_id: document for document in candidates}
            if len(ranked_ids) != len(set(ranked_ids)):
                raise ValueError("reranker must return a ranking without duplicate documents")
            if any(doc_id not in docs_by_id for doc_id in ranked_ids):
                raise ValueError("reranker selected a document outside the candidate pool")
            selected = [docs_by_id[doc_id] for doc_id in ranked_ids if doc_id in docs_by_id]
            if not selected:
                raise ValueError("reranker selected no documents from the candidate pool")
            reader_output = self.reader.answer(query, context, selected, gold_answer)
            similarities = self.similarity(selected)
            reward = answer_aware_reward(
                prediction=reader_output.answer,
                gold_answer=gold_answer,
                evidence_probability=reader_output.gold_probability,
                no_evidence_probability=baseline,
                document_similarities=similarities,
                accuracy_weight=self.reward_config.accuracy_weight,
                information_gain_weight=self.reward_config.information_gain_weight,
                penalty_weight=self.reward_config.penalty_weight,
                evidence_texts=[document.text for document in selected],
                accuracy_mode=self.reward_config.accuracy_mode,
                evidence_token_log_probs=reader_output.gold_token_log_probs,
                no_evidence_token_log_probs=baseline_output.gold_token_log_probs,
                token_top_k=self.reward_config.token_top_k,
                token_weight=self.reward_config.token_weight,
                rank_decay=self.reward_config.rank_decay,
            )
            trajectory = RetrieveUniTrajectory(
                query=query,
                rewrites=tuple(rewrites),
                candidate_doc_ids=tuple(document.doc_id for document in candidates),
                ranked_doc_ids=ranked_ids,
                answer=reader_output.answer,
                gold_answer=gold_answer,
                reward=reward.total,
                reward_components={
                    "accuracy": reward.accuracy,
                    "information_gain": reward.information_gain,
                    "redundancy": reward.redundancy,
                    "total": reward.total,
                },
                metadata={
                    "no_evidence_probability": baseline,
                    "evidence_probability": reader_output.gold_probability,
                },
            )
            rollouts.append(
                JointRollout(
                    trajectory=trajectory,
                    rewrite=rewrite_action,
                    ranking=ranking_action,
                    context=context,
                    candidates=tuple(candidates),
                )
            )
        return rollouts

    def sampler_for(self, gold_answer: str) -> GroupSampler:
        """Return a trainer-compatible sampler with gold answer captured."""

        return lambda query, context, group_size: self.sample_group(query, context, gold_answer, group_size)


def _normalize_rewrites(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, Iterable):
        raise TypeError("rewrite policy action must be a string or iterable of strings")
    rewrites = [str(item).strip() for item in value if str(item).strip()]
    if not rewrites:
        raise ValueError("rewrite policy returned no non-empty rewrites")
    return list(dict.fromkeys(rewrites))


def _dedupe_documents(documents: Sequence[RetrievedDocument]) -> list[RetrievedDocument]:
    by_id: dict[str, RetrievedDocument] = {}
    for document in documents:
        if document.doc_id not in by_id:
            by_id[document.doc_id] = document
    return list(by_id.values())
