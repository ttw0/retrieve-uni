"""Dependency-free end-to-end Retrieve-Uni smoke backend."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

from .environment import ReaderOutput, RetrievedDocument, RetrieveUniEnvironment
from .joint_grpo import GRPOConfig, PolicyAction
from .listwise import ListwiseRankingPolicy
from .pipeline import run_environment_grpo
from .policies import CallableRewritePolicy, ConditionalScoredListwisePolicy
from .prompts import prompt_hashes


class ToyRetriever:
    def __init__(self, corpus: Sequence[RetrievedDocument]) -> None:
        self.corpus = list(corpus)

    def retrieve(self, _query: str, _context: Any, rewrites: Sequence[str]) -> Sequence[RetrievedDocument]:
        query = " ".join(rewrites).lower()
        ranked = sorted(
            self.corpus,
            key=lambda document: float(any(token in document.text.lower() for token in query.split())),
            reverse=True,
        )
        return ranked


class ToyReader:
    def answer(
        self,
        _query: str,
        _context: Any,
        documents: Sequence[RetrievedDocument],
        gold_answer: str,
    ) -> ReaderOutput:
        if not documents:
            return ReaderOutput("unknown", 0.05)
        supports_answer = any(gold_answer.lower() in document.text.lower() for document in documents)
        return ReaderOutput(gold_answer if supports_answer else "wrong", 0.9 if supports_answer else 0.1)


def _toy_similarity(documents: Sequence[RetrievedDocument]) -> list[list[float]]:
    return [
        [1.0 if left.doc_id == right.doc_id else 0.2 for right in documents]
        for left in documents
    ]


def build_toy_environment(seed: int = 20260825) -> RetrieveUniEnvironment:
    corpus = [
        RetrievedDocument("doc-1", "Chen Tianhua authored Meng Hui Tou and Jing Shi Zhong."),
        RetrievedDocument("doc-2", "A distractor document about modern Chinese history."),
        RetrievedDocument("doc-3", "A second distractor with unrelated information."),
        RetrievedDocument("doc-4", "An additional historical reference."),
    ]
    rng = random.Random(seed)

    def rewrite_sampler(query: str, _context: Any) -> tuple[tuple[str, ...], float, float]:
        candidates = ((query,), (f"{query} evidence",))
        return candidates[rng.randrange(len(candidates))], 0.0, 0.0

    rewriter = CallableRewritePolicy(
        sampler=rewrite_sampler,
        log_prob_fn=lambda _query, _context, _rewrites: 0.0,
    )
    reranker = ConditionalScoredListwisePolicy(
        score_fn=lambda _query, _context, rewrites, candidates, selected: {
            document.doc_id: (2.0 if "evidence" in " ".join(rewrites) and document.doc_id == "doc-1" else 0.0)
            for document in candidates
        },
        reference_score_fn=lambda _query, _context, _rewrites, candidates, _selected: {
            document.doc_id: 0.0 for document in candidates
        },
        sampler=ListwiseRankingPolicy(seed=seed),
    )
    return RetrieveUniEnvironment(
        rewriter=rewriter,
        retriever=ToyRetriever(corpus),
        reranker=reranker,
        reader=ToyReader(),
        similarity=_toy_similarity,
        candidate_top_k=4,
        top_k=2,
    )


def run_smoke(*, output_dir: str | Path = "retrieve_uni_runs/toy", seed: int = 20260825, group_size: int = 4) -> dict[str, Any]:
    environment = build_toy_environment(seed)
    updates: list[dict[str, Any]] = []

    def update(name: str):
        def callback(_rows, objectives, advantages, batch=None):
            updates.append(
                {
                    "policy": name,
                    "rows": len(objectives),
                    "mean_advantage": sum(advantages) / len(advantages),
                    "mean_joint_ratio": sum(batch.joint_ratios) / len(batch.joint_ratios) if batch else None,
                }
            )
            return {"rows": len(objectives), "policy": name}

        return callback

    requests = [
        ("Which bourgeois revolutionary figure authored Meng Hui Tou and Jing Shi Zhong?", {}, "Chen Tianhua"),
        ("Which person authored Meng Hui Tou and Jing Shi Zhong?", {}, "Chen Tianhua"),
    ]
    stats = run_environment_grpo(
        requests,
        environment=environment,
        current_log_prob=lambda rollout: (rollout.rewrite.behavior_log_prob, rollout.ranking.behavior_log_prob),
        config=GRPOConfig(group_size=group_size),
        update_rewriter=update("rewriter"),
        update_reranker=update("reranker"),
    )
    result = {"stats": stats, "updates": updates, "backend": "toy", "seed": seed, "prompt_hashes": prompt_hashes()}
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a dependency-free Retrieve-Uni end-to-end smoke.")
    parser.add_argument("--output-dir", default="retrieve_uni_runs/toy")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--group-size", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_smoke(output_dir=args.output_dir, seed=args.seed, group_size=args.group_size), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
