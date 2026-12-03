"""Adapters that expose the existing RAG implementation under paper terms."""

from __future__ import annotations

from typing import Any


def run_rollout(**kwargs: Any) -> dict[str, Any]:
    """Run the fixed-retriever rollout used to materialize trajectories.

    The implementation is kept in ``src.training.rag_rollout`` so existing
    scripts and artifacts remain compatible.
    """

    from src.training.rag_rollout import run_rag_rollout

    return run_rag_rollout(**kwargs)


def run_joint(**kwargs: Any) -> dict[str, Any]:
    """Run the current Stage 2 rewriter/reranker training adapter."""

    from src.training.joint_train import run_joint_training

    return run_joint_training(**kwargs)


def run_grpo(
    groups: Any,
    *,
    current_log_prob: Any,
    config: Any = None,
    update_rewriter: Any = None,
    update_reranker: Any = None,
) -> dict[str, Any]:
    """Run one backend-independent shared-reward GRPO update.

    ``groups`` contains freshly sampled :class:`JointRollout` objects. Model
    adapters provide current log-probability evaluation and optimizer callbacks;
    see ``retrieve_uni.joint_grpo`` for the callback contracts.
    """

    from dataclasses import asdict

    from .joint_grpo import JointGRPOTrainer

    stats = JointGRPOTrainer(config).step(
        groups,
        current_log_prob=current_log_prob,
        update_rewriter=update_rewriter,
        update_reranker=update_reranker,
    )
    return asdict(stats)


def run_environment_grpo(
    requests: Any,
    *,
    environment: Any,
    current_log_prob: Any,
    config: Any = None,
    update_rewriter: Any = None,
    update_reranker: Any = None,
) -> dict[str, Any]:
    """Collect strict end-to-end groups and apply one shared GRPO update.

    ``requests`` contains ``(query, context, gold_answer)`` tuples. The fixed
    retriever and reader are owned by ``environment``; only the two policies
    are updated through the callbacks.
    """

    from dataclasses import asdict

    from .joint_grpo import JointGRPOTrainer

    if update_rewriter is None or update_reranker is None:
        raise ValueError(
            "strict Retrieve-Uni GRPO requires update_rewriter and update_reranker callbacks; "
            "use run_grpo for diagnostics without optimizer updates"
        )
    trainer = JointGRPOTrainer(config)
    groups = [
        environment.sample_group(query, context, gold_answer, trainer.config.group_size)
        for query, context, gold_answer in requests
    ]
    stats = trainer.step(
        groups,
        current_log_prob=current_log_prob,
        update_rewriter=update_rewriter,
        update_reranker=update_reranker,
    )
    return asdict(stats)


def paper_stage_map() -> dict[str, dict[str, str]]:
    """Return the stable mapping from paper stages to canonical modules."""

    return {
        "rewrite": {
            "paper": "pi_theta1: q,c -> r",
            "implementation": "src.rewriter.generate_rewrites",
        },
        "retrieve": {
            "paper": "fixed T: r -> D(r)",
            "implementation": "src.retriever.faiss_index + src.training.rag_rollout",
        },
        "rerank": {
            "paper": "pi_theta2: q,c,r,D(r) -> d",
            "implementation": "src.reranker.cross_encoder + src.training.reranker_ce",
        },
        "answer": {
            "paper": "fixed G: q,c,d -> y",
            "implementation": "retrieve_uni.torch_adapters.TransformersProbabilityReader (strict); src readers (legacy)",
        },
        "reward": {
            "paper": "accuracy + information gain - redundancy",
            "implementation": "src.rewards.compose + retrieve_uni.reward",
        },
        "optimization": {
            "paper": "joint GRPO with shared advantage",
            "implementation": "retrieve_uni.joint_grpo; legacy staged KTO + pairwise remains available",
        },
    }
