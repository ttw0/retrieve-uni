"""Paper-aligned facade for the Retrieve-Uni experiment code.

The canonical implementation remains under :mod:`src`.  This package groups
the public contracts and adapters that correspond to the paper's trajectory
``q -> r -> D(r) -> d -> y -> R`` without duplicating model code.
"""

from .grpo import grpo_loss, group_relative_advantages, joint_clipped_objective, sampled_kl
from .joint_grpo import GRPOConfig, GRPOUpdateBatch, JointGRPOTrainer, JointRollout, PolicyAction
from .listwise import ListwiseRankingPolicy
from .environment import CallableReader, ReaderOutput, RetrievedDocument, RetrieveUniEnvironment, RewardConfig
from .policies import (
    CallableRewritePolicy,
    ConditionalScoredListwisePolicy,
    ScoredListwisePolicy,
    current_joint_log_prob,
)
from .torch_adapters import (
    build_reranker_prompt,
    QwenCausalRerankerPolicy,
    TorchConditionalRerankerPolicy,
    TransformersProbabilityReader,
    TransformersRewritePolicy,
)
from .pipeline import run_environment_grpo, run_grpo, run_joint, run_rollout
from .prompts import load_prompt, prompt_hashes
from .reward import AnswerAwareReward, answer_aware_reward
from .retrieval import DenseFaissRetriever, JsonlLexicalRetriever, load_corpus
from .evaluation import evaluate_rows, hit_at_k, ndcg_at_k, reciprocal_rank
from .trajectory import RetrieveUniTrajectory
from .pairwise import mean_pairwise_logistic_loss, pairwise_logistic_loss

__all__ = [
    "AnswerAwareReward",
    "RetrieveUniTrajectory",
    "answer_aware_reward",
    "JsonlLexicalRetriever",
    "DenseFaissRetriever",
    "load_corpus",
    "evaluate_rows",
    "hit_at_k",
    "reciprocal_rank",
    "ndcg_at_k",
    "pairwise_logistic_loss",
    "mean_pairwise_logistic_loss",
    "grpo_loss",
    "group_relative_advantages",
    "joint_clipped_objective",
    "sampled_kl",
    "GRPOConfig",
    "GRPOUpdateBatch",
    "JointGRPOTrainer",
    "JointRollout",
    "PolicyAction",
    "ListwiseRankingPolicy",
    "ReaderOutput",
    "CallableReader",
    "RetrievedDocument",
    "RetrieveUniEnvironment",
    "RewardConfig",
    "CallableRewritePolicy",
    "ScoredListwisePolicy",
    "ConditionalScoredListwisePolicy",
    "current_joint_log_prob",
    "TransformersRewritePolicy",
    "build_reranker_prompt",
    "TorchConditionalRerankerPolicy",
    "QwenCausalRerankerPolicy",
    "TransformersProbabilityReader",
    "run_joint",
    "run_grpo",
    "run_environment_grpo",
    "run_rollout",
    "load_prompt",
    "prompt_hashes",
]
