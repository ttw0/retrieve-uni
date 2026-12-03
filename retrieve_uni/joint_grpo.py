"""Backend-independent joint GRPO trainer for Retrieve-Uni trajectories.

The trainer deliberately separates algorithmic bookkeeping from model code.
Transformers/PEFT adapters can provide the three callbacks below without
forcing the repository's CPU test environment to install GPU dependencies.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .grpo import (
    grpo_loss,
    group_relative_advantages,
    joint_clipped_objective,
    sampled_kl,
)
from .trajectory import RetrieveUniTrajectory


@dataclass(frozen=True)
class PolicyAction:
    """Sampled action and behavior/reference log-probabilities."""

    value: Any
    behavior_log_prob: float
    reference_log_prob: float


@dataclass(frozen=True)
class JointRollout:
    """One complete ``q -> r -> D(r) -> d -> y -> R`` trajectory."""

    trajectory: RetrieveUniTrajectory
    rewrite: PolicyAction
    ranking: PolicyAction
    context: Any = None
    candidates: tuple[Any, ...] = ()


@dataclass(frozen=True)
class GRPOConfig:
    group_size: int = 4
    clip_epsilon: float = 0.2
    kl_beta_rewriter: float = 0.03
    kl_beta_reranker: float = 0.03
    advantage_epsilon: float = 1e-8

    def validate(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2 for relative advantages")
        if not 0.0 < self.clip_epsilon < 1.0:
            raise ValueError("clip_epsilon must be in (0, 1)")
        if self.kl_beta_rewriter < 0.0 or self.kl_beta_reranker < 0.0:
            raise ValueError("KL coefficients must be non-negative")
        if self.advantage_epsilon <= 0.0:
            raise ValueError("advantage_epsilon must be positive")


@dataclass(frozen=True)
class JointGRPOStats:
    queries: int
    trajectories: int
    mean_reward: float
    mean_advantage: float
    rewriter_loss: float
    reranker_loss: float
    mean_joint_objective: float
    mean_rewriter_kl: float
    mean_reranker_kl: float
    update_result: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GRPOUpdateBatch:
    """Inputs shared with both policy optimizers for one joint update."""

    rollouts: Sequence[JointRollout]
    objectives: Sequence[float]
    advantages: Sequence[float]
    joint_ratios: Sequence[float]
    rewriter_log_ratios: Sequence[float]
    reranker_log_ratios: Sequence[float]


class CurrentLogProb(Protocol):
    def __call__(self, rollout: JointRollout) -> tuple[float, float]:
        """Return current rewriter and reranker log-probabilities."""


class PolicyUpdate(Protocol):
    def __call__(
        self,
        rollouts: Sequence[JointRollout],
        objectives: Sequence[float],
        advantages: Sequence[float],
        batch: GRPOUpdateBatch | None = None,
    ) -> Mapping[str, Any] | None:
        """Apply one optimizer update for one policy."""


class GroupSampler(Protocol):
    def __call__(self, query: str, context: Any, group_size: int) -> Sequence[JointRollout]:
        """Sample complete trajectories for one input query."""


class JointGRPOTrainer:
    """Compute and dispatch one or more shared-reward GRPO updates.

    ``current_log_prob`` evaluates both policies under the current parameters;
    the behavior/reference values are captured in :class:`PolicyAction` at
    sampling time. The same clipped objective is dispatched to both update
    callbacks, which is the coupling required by the paper.
    """

    def __init__(self, config: GRPOConfig | Mapping[str, Any] | None = None) -> None:
        if isinstance(config, Mapping):
            config = GRPOConfig(**dict(config))
        self.config = config or GRPOConfig()
        self.config.validate()

    def step(
        self,
        groups: Iterable[Sequence[JointRollout]],
        *,
        current_log_prob: CurrentLogProb,
        update_rewriter: PolicyUpdate | None = None,
        update_reranker: PolicyUpdate | None = None,
    ) -> JointGRPOStats:
        normalized_groups = [self._validate_group(group) for group in groups]
        if not normalized_groups:
            return JointGRPOStats(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        all_rollouts: list[JointRollout] = []
        all_objectives: list[float] = []
        all_advantages: list[float] = []
        all_joint_ratios: list[float] = []
        all_rewriter_log_ratios: list[float] = []
        all_reranker_log_ratios: list[float] = []
        rewriter_kls: list[float] = []
        reranker_kls: list[float] = []
        rewards: list[float] = []
        for group in normalized_groups:
            group_rewards = [self._reward(item) for item in group]
            advantages = group_relative_advantages(group_rewards, self.config.advantage_epsilon)
            rewriter_ratios: list[float] = []
            reranker_ratios: list[float] = []
            for rollout in group:
                current_rewriter, current_reranker = current_log_prob(rollout)
                rewriter_ratios.append(current_rewriter - rollout.rewrite.behavior_log_prob)
                reranker_ratios.append(current_reranker - rollout.ranking.behavior_log_prob)
                rewriter_kls.append(sampled_kl(current_rewriter, rollout.rewrite.reference_log_prob))
                reranker_kls.append(sampled_kl(current_reranker, rollout.ranking.reference_log_prob))
            objectives = joint_clipped_objective(
                rewriter_ratios,
                reranker_ratios,
                advantages,
                clip_epsilon=self.config.clip_epsilon,
            )
            all_rollouts.extend(group)
            all_objectives.extend(objectives)
            all_advantages.extend(advantages)
            all_joint_ratios.extend(
                [
                    math.exp(rewriter_ratio + reranker_ratio)
                    for rewriter_ratio, reranker_ratio in zip(rewriter_ratios, reranker_ratios)
                ]
            )
            all_rewriter_log_ratios.extend(rewriter_ratios)
            all_reranker_log_ratios.extend(reranker_ratios)
            rewards.extend(group_rewards)

        rewriter_loss = grpo_loss(
            all_objectives,
            rewriter_kls,
            kl_beta=self.config.kl_beta_rewriter,
        )
        reranker_loss = grpo_loss(
            all_objectives,
            reranker_kls,
            kl_beta=self.config.kl_beta_reranker,
        )
        update_result: dict[str, Any] = {}
        update_batch = GRPOUpdateBatch(
            rollouts=all_rollouts,
            objectives=all_objectives,
            advantages=all_advantages,
            joint_ratios=all_joint_ratios,
            rewriter_log_ratios=all_rewriter_log_ratios,
            reranker_log_ratios=all_reranker_log_ratios,
        )
        if update_rewriter is not None:
            update_result["rewriter"] = _invoke_update(update_rewriter, update_batch)
        if update_reranker is not None:
            update_result["reranker"] = _invoke_update(update_reranker, update_batch)
        count = len(all_rollouts)
        return JointGRPOStats(
            queries=len(normalized_groups),
            trajectories=count,
            mean_reward=sum(rewards) / count,
            mean_advantage=sum(all_advantages) / count,
            rewriter_loss=rewriter_loss,
            reranker_loss=reranker_loss,
            mean_joint_objective=sum(all_objectives) / count,
            mean_rewriter_kl=sum(rewriter_kls) / count,
            mean_reranker_kl=sum(reranker_kls) / count,
            update_result=update_result,
        )

    def collect_and_step(
        self,
        requests: Iterable[tuple[str, Any]],
        *,
        sampler: GroupSampler,
        current_log_prob: CurrentLogProb,
        update_rewriter: PolicyUpdate | None = None,
        update_reranker: PolicyUpdate | None = None,
    ) -> JointGRPOStats:
        """Sample fresh on-policy groups, then run one joint update."""

        groups = [sampler(query, context, self.config.group_size) for query, context in requests]
        return self.step(
            groups,
            current_log_prob=current_log_prob,
            update_rewriter=update_rewriter,
            update_reranker=update_reranker,
        )

    def _validate_group(self, group: Sequence[JointRollout]) -> list[JointRollout]:
        if len(group) != self.config.group_size:
            raise ValueError(
                f"each query group must contain exactly {self.config.group_size} trajectories; got {len(group)}"
            )
        return list(group)

    @staticmethod
    def _reward(rollout: JointRollout) -> float:
        if rollout.trajectory.reward is None:
            raise ValueError("every rollout must contain a scalar shared trajectory reward")
        return float(rollout.trajectory.reward)


def _invoke_update(callback: PolicyUpdate, batch: GRPOUpdateBatch) -> Mapping[str, Any]:
    """Support the original three-argument callback while exposing joint ratios."""

    try:
        parameters = inspect.signature(callback).parameters.values()
        accepts_batch = any(parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters) or len(
            [parameter for parameter in parameters if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        ) >= 4
    except (TypeError, ValueError):
        accepts_batch = True
    if accepts_batch:
        return callback(batch.rollouts, batch.objectives, batch.advantages, batch) or {}
    return callback(batch.rollouts, batch.objectives, batch.advantages) or {}
