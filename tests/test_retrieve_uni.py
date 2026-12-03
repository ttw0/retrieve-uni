from __future__ import annotations

from pathlib import Path
import pytest

from retrieve_uni.grpo import group_relative_advantages, joint_clipped_objective
from retrieve_uni.joint_grpo import GRPOConfig, JointGRPOTrainer, JointRollout, PolicyAction
from retrieve_uni.listwise import ListwiseRankingPolicy
from retrieve_uni.environment import ReaderOutput, RetrievedDocument, RetrieveUniEnvironment
from retrieve_uni.policies import (
    CallableRewritePolicy,
    ConditionalScoredListwisePolicy,
    ScoredListwisePolicy,
    current_joint_log_prob,
)
from retrieve_uni.pipeline import run_environment_grpo
from retrieve_uni.retrieval import JsonlLexicalRetriever
from retrieve_uni.pipeline import run_grpo
from retrieve_uni.reward import answer_aware_reward, redundancy_penalty
from retrieve_uni.reward import retrieval_answer_jaccard, weighted_probability
from retrieve_uni.evaluation import evaluate_rows
from retrieve_uni.pairwise import pairwise_logistic_loss
from retrieve_uni.torch_adapters import build_reranker_prompt
from retrieve_uni.trajectory import RetrieveUniTrajectory


def test_group_relative_advantages_is_query_local_and_centered() -> None:
    values = group_relative_advantages([1.0, 2.0, 3.0])
    assert sum(values) == pytest.approx(0.0)
    assert values[0] < values[1] < values[2]


def test_joint_objective_combines_two_policy_ratios() -> None:
    values = joint_clipped_objective([0.0, 0.0], [0.0, 0.0], [1.0, -1.0])
    assert values == pytest.approx([1.0, -1.0])
    clipped = joint_clipped_objective([1.0], [1.0], [1.0], clip_epsilon=0.2)
    assert clipped == pytest.approx([1.2])


def test_answer_aware_reward_contains_information_gain_and_redundancy() -> None:
    reward = answer_aware_reward(
        prediction="Chen Tianhua",
        gold_answer="Chen Tianhua",
        evidence_probability=0.9,
        no_evidence_probability=0.2,
        document_similarities=((1.0,), (0.8, 1.0)),
    )
    assert reward.accuracy == pytest.approx(1.0)
    assert reward.information_gain == pytest.approx(0.7)
    assert reward.redundancy == pytest.approx(0.4)


def test_redundancy_penalty_ignores_self_and_future_documents() -> None:
    assert redundancy_penalty(((1.0,), (0.5, 1.0), (0.2, 0.7, 1.0))) == pytest.approx(0.4)


def test_paper_reward_helpers_cover_jaccard_and_prefix_probability() -> None:
    assert retrieval_answer_jaccard(["答案来自甲文档"], "答案") > 0.0
    assert weighted_probability((-0.1, -1.0), top_k=1, first_token_weight=2.0) > weighted_probability(
        (-1.0, -0.1), top_k=1, first_token_weight=2.0
    )


def test_paper_evaluation_metrics() -> None:
    metrics = evaluate_rows(
        [{"ranked_doc_ids": ["d2", "d1"], "evidence": ["d1"], "answer_equivalent": 1.0}]
    )
    assert metrics["answer_accuracy"] == pytest.approx(1.0)
    assert metrics["hit_at_5"] == pytest.approx(1.0)
    assert metrics["mrr_at_10"] == pytest.approx(0.5)


def test_appendix_pairwise_loss_prefers_positive_margin() -> None:
    assert pairwise_logistic_loss(2.0, 0.0, margin=0.1) < pairwise_logistic_loss(0.0, 2.0, margin=0.1)


def test_qwen_reranker_prompt_is_prefix_conditioned_and_id_constrained() -> None:
    live_prompt = (Path(__file__).parents[1] / "retrieve_uni/prompts/qwen3_8b_reranker_prompts/system.txt").read_text(encoding="utf-8")
    prompt = build_reranker_prompt(
        live_prompt,
        query="问题",
        rewrites=["改写问题"],
        candidates=[RetrievedDocument("d1", "证据一"), RetrievedDocument("d2", "证据二")],
        selected=["d1"],
    )
    assert "已选择文档前缀：d1" in prompt
    assert "[d2] 证据二" in prompt
    assert "只能从候选文档池中选择一个文档 ID" in prompt
    assert prompt.endswith("下一文档 ID：")


def test_qwen_reranker_live_prompt_reload(tmp_path: Path) -> None:
    from retrieve_uni.torch_adapters import QwenCausalRerankerPolicy

    prompt_path = tmp_path / "system.txt"
    prompt_path.write_text("版本一", encoding="utf-8")
    policy = object.__new__(QwenCausalRerankerPolicy)
    policy.ranking_prompt_path = str(prompt_path)
    policy.live_prompt_reload = True
    policy.ranking_system_prompt = ""
    policy._ranking_prompt_mtime_ns = None
    assert policy._current_ranking_system_prompt() == "版本一"
    prompt_path.write_text("版本二", encoding="utf-8")
    assert policy._current_ranking_system_prompt() == "版本二"


def test_trajectory_accepts_existing_rollout_field_names() -> None:
    trajectory = RetrieveUniTrajectory.from_mapping(
        {
            "query": "q",
            "rewrites": ["r"],
            "retrieved_doc_ids": ["d1", "d2"],
            "reranked_doc_ids": ["d2", "d1"],
            "predicted_answer": "a",
            "reward": {"qa": 0.5},
        }
    )
    assert trajectory.candidate_doc_ids == ("d1", "d2")
    assert trajectory.ranked_doc_ids == ("d2", "d1")
    assert trajectory.reward_components == {"qa": 0.5}


def test_listwise_policy_samples_unique_order_and_scores_it() -> None:
    policy = ListwiseRankingPolicy(seed=7)
    decision = policy.sample(
        ["d1", "d2", "d3"],
        {"d1": 3.0, "d2": 1.0, "d3": 0.0},
        top_k=3,
    )
    assert len(decision.value) == 3
    assert len(set(decision.value)) == 3
    assert decision.behavior_log_prob <= 0.0
    assert decision.reference_log_prob <= 0.0
    assert policy.log_prob(decision.value, ["d1", "d2", "d3"], {"d1": 3.0, "d2": 1.0, "d3": 0.0}) == pytest.approx(
        decision.behavior_log_prob
    )


def test_conditional_listwise_policy_scores_each_selected_prefix() -> None:
    prefixes = []
    policy = ConditionalScoredListwisePolicy(
        score_fn=lambda _q, _c, _r, _docs, selected: prefixes.append(tuple(selected)) or {
            "d1": 2.0 if not selected else 0.0,
            "d2": 1.0,
            "d3": 0.5,
        },
        reference_score_fn=lambda _q, _c, _r, _docs, _selected: {"d1": 2.0, "d2": 1.0, "d3": 0.5},
        sampler=ListwiseRankingPolicy(seed=2),
    )
    docs = [RetrievedDocument("d1", ""), RetrievedDocument("d2", ""), RetrievedDocument("d3", "")]
    action = policy.sample("q", {}, [], docs, top_k=3)
    assert len(prefixes) == 3
    assert prefixes[0] == ()
    assert prefixes[1] == (action.value[0],)
    assert prefixes[2] == action.value[:2]


def test_joint_grpo_uses_one_shared_objective_for_both_updates() -> None:
    def rollout(reward: float, offset: float) -> JointRollout:
        return JointRollout(
            trajectory=RetrieveUniTrajectory(query="q", reward=reward),
            rewrite=PolicyAction("rewrite", -0.5 + offset, -0.6),
            ranking=PolicyAction(("d1",), -0.4 + offset, -0.5),
        )

    groups = [[rollout(0.0, 0.0), rollout(1.0, 0.0), rollout(2.0, 0.0)]]
    captured: list[tuple[list[float], list[float]]] = []

    def update_rewriter(_rows, objectives, advantages):
        captured.append((list(objectives), list(advantages)))
        return {"updated": True}

    def update_reranker(_rows, objectives, advantages):
        captured.append((list(objectives), list(advantages)))
        return {"updated": True}

    stats = JointGRPOTrainer(GRPOConfig(group_size=3)).step(
        groups,
        current_log_prob=lambda item: (
            item.rewrite.behavior_log_prob,
            item.ranking.behavior_log_prob,
        ),
        update_rewriter=update_rewriter,
        update_reranker=update_reranker,
    )
    assert stats.trajectories == 3
    assert stats.mean_reward == pytest.approx(1.0)
    assert captured[0] == captured[1]
    assert stats.update_result["rewriter"]["updated"] is True
    assert stats.update_result["reranker"]["updated"] is True


def test_joint_grpo_exposes_product_importance_ratio_to_policy_updates() -> None:
    rows = [
        JointRollout(
            trajectory=RetrieveUniTrajectory(query="q", reward=float(index)),
            rewrite=PolicyAction("r", 0.0, 0.0),
            ranking=PolicyAction(("d",), 0.0, 0.0),
        )
        for index in range(2)
    ]
    received = []

    def update(_rows, _objectives, _advantages, batch):
        received.append(list(batch.joint_ratios))
        return {}

    JointGRPOTrainer(GRPOConfig(group_size=2)).step(
        [rows],
        current_log_prob=lambda _item: (0.0, 0.0),
        update_rewriter=update,
        update_reranker=update,
    )
    assert received == [[pytest.approx(1.0), pytest.approx(1.0)], [pytest.approx(1.0), pytest.approx(1.0)]]


def test_joint_grpo_rejects_incomplete_query_groups() -> None:
    trainer = JointGRPOTrainer(GRPOConfig(group_size=2))
    item = JointRollout(
        trajectory=RetrieveUniTrajectory(query="q", reward=1.0),
        rewrite=PolicyAction("r", 0.0, 0.0),
        ranking=PolicyAction(("d",), 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="exactly 2 trajectories"):
        trainer.step([[item]], current_log_prob=lambda _item: (0.0, 0.0))


def test_pipeline_run_grpo_returns_serializable_stats() -> None:
    rows = [
        JointRollout(
            trajectory=RetrieveUniTrajectory(query="q", reward=float(index)),
            rewrite=PolicyAction("r", 0.0, 0.0),
            ranking=PolicyAction(("d",), 0.0, 0.0),
        )
        for index in range(2)
    ]
    result = run_grpo(
        [rows],
        current_log_prob=lambda _item: (0.0, 0.0),
        config={"group_size": 2},
    )
    assert result["queries"] == 1
    assert result["trajectories"] == 2


def test_environment_builds_strict_shared_reward_trajectory() -> None:
    documents = [RetrievedDocument("d1", "supporting evidence"), RetrievedDocument("d2", "distractor")]

    rewriter = CallableRewritePolicy(
        sampler=lambda _query, _context: (("rewritten query",), -0.2, -0.3),
        log_prob_fn=lambda _query, _context, _rewrites: -0.2,
    )

    class Retriever:
        def retrieve(self, _query, _context, _rewrites):
            return documents

    reranker = ScoredListwisePolicy(
        score_fn=lambda _query, _context, _rewrites, _candidates: {"d1": 2.0, "d2": 0.0},
        reference_score_fn=lambda _query, _context, _rewrites, _candidates: {"d1": 2.0, "d2": 0.0},
        sampler=ListwiseRankingPolicy(seed=3),
    )

    class Reader:
        def answer(self, _query, _context, selected, _gold):
            if not selected:
                return ReaderOutput("unknown", 0.1)
            return ReaderOutput("answer" if selected[0].doc_id == "d1" else "wrong", 0.8)

    environment = RetrieveUniEnvironment(
        rewriter=rewriter,
        retriever=Retriever(),
        reranker=reranker,
        reader=Reader(),
        similarity=lambda selected: [[1.0] if index == 0 else [0.2, 1.0] for index, _ in enumerate(selected)],
        top_k=1,
    )
    group = environment.sample_group("q", {}, "answer", 2)
    assert len(group) == 2
    assert group[0].trajectory.candidate_doc_ids == ("d1", "d2")
    assert group[0].trajectory.ranked_doc_ids == ("d1",)
    assert group[0].trajectory.reward_components["information_gain"] == pytest.approx(0.7)
    assert current_joint_log_prob(rewriter, reranker, group[0]) == pytest.approx(
        (group[0].rewrite.behavior_log_prob, group[0].ranking.behavior_log_prob)
    )


def test_environment_grpo_pipeline_collects_and_updates_both_policies() -> None:
    document = RetrievedDocument("d1", "evidence")
    rewriter = CallableRewritePolicy(
        sampler=lambda _query, _context: (("rewrite",), 0.0, 0.0),
        log_prob_fn=lambda _query, _context, _rewrites: 0.0,
    )

    class Retriever:
        def retrieve(self, _query, _context, _rewrites):
            return [document]

    class Reranker:
        def sample(self, _query, _context, _rewrites, _candidates, *, top_k):
            return PolicyAction(("d1",), 0.0, 0.0)

    class Reader:
        def answer(self, _query, _context, _documents, _gold):
            return ReaderOutput("answer", 0.9 if _documents else 0.1)

    environment = RetrieveUniEnvironment(
        rewriter=rewriter,
        retriever=Retriever(),
        reranker=Reranker(),
        reader=Reader(),
        similarity=lambda _selected: [[1.0]],
    )
    calls = []
    result = run_environment_grpo(
        [("q", {}, "answer")],
        environment=environment,
        current_log_prob=lambda rollout: (
            rollout.rewrite.behavior_log_prob,
            rollout.ranking.behavior_log_prob,
        ),
        config={"group_size": 2},
        update_rewriter=lambda rows, objectives, advantages: calls.append(("rewrite", len(rows))) or {},
        update_reranker=lambda rows, objectives, advantages: calls.append(("rank", len(rows))) or {},
    )
    assert result["queries"] == 1
    assert calls == [("rewrite", 2), ("rank", 2)]


def test_strict_environment_pipeline_requires_both_policy_updates() -> None:
    with pytest.raises(ValueError, match="requires update_rewriter and update_reranker"):
        run_environment_grpo(
            [],
            environment=None,
            current_log_prob=lambda _rollout: (0.0, 0.0),
            config={"group_size": 2},
        )


def test_jsonl_lexical_retriever_is_self_contained(tmp_path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        '{"doc_id":"d1","title":"Title","text":"Chen Tianhua evidence"}\n'
        '{"doc_id":"d2","text":"unrelated"}\n',
        encoding="utf-8",
    )
    retriever = JsonlLexicalRetriever(corpus)
    results = retriever.retrieve("Chen Tianhua", {}, [])
    assert results[0].doc_id == "d1"
