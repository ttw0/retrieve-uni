"""Minimal real-model runner for the strict Retrieve-Uni pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .environment import RetrievedDocument, RetrieveUniEnvironment, RewardConfig
from .joint_grpo import GRPOConfig
from .pipeline import run_environment_grpo
from .policies import current_joint_log_prob
from .prompts import prompt_hashes
from .torch_adapters import (
    QwenCausalRerankerPolicy,
    TorchConditionalRerankerPolicy,
    TransformersProbabilityReader,
    TransformersRewritePolicy,
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


class SentenceTransformerSimilarity:
    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("cosine similarity requires sentence-transformers") from exc
        self._model = SentenceTransformer(model_name, cache_folder=cache_dir)

    def __call__(self, documents: Sequence[RetrievedDocument]) -> list[list[float]]:
        if not documents:
            return []
        embeddings = self._model.encode(
            [document.text for document in documents],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        matrix = embeddings @ embeddings.T
        return [[float(value) for value in row] for row in matrix]


def load_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("run_gpu.py requires pyyaml") from exc
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_gpu(
    *,
    config_path: str | Path,
    max_queries: int = 32,
    steps: int = 1,
) -> dict[str, Any]:
    config = load_config(config_path)
    model_cfg = config["models"]
    retrieval_cfg = config["retrieval"]
    reward_cfg = config["reward"]
    grpo_cfg = GRPOConfig(**config["grpo"])
    output_dir = Path(str(config["run"]["output_dir"]).replace("<run_id>", config["run"].get("name", "run")))
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    rewriter = TransformersRewritePolicy(
        base_model=model_cfg["rewriter_base_model"],
        checkpoint=model_cfg["rewriter_checkpoint"],
        reference_checkpoint=model_cfg["rewriter_reference_checkpoint"],
        cache_dir=model_cfg.get("cache_dir"),
        rewrite_count=int(config.get("generation", {}).get("rewrite_count", 1)),
        max_new_tokens=int(config.get("generation", {}).get("max_new_tokens", 64)),
        temperature=float(config.get("generation", {}).get("train_temperature", 0.7)),
        prompt_profile=config.get("prompts", {}).get("rewriter_profile", "default"),
        prompt_dir=config.get("prompts", {}).get("directory"),
        load_in_4bit=bool(model_cfg.get("rewriter_load_in_4bit", False)),
        use_lora=bool(model_cfg.get("rewriter_use_lora", False)),
        lora_r=int(model_cfg.get("rewriter_lora", {}).get("r", 16)),
        lora_alpha=int(model_cfg.get("rewriter_lora", {}).get("alpha", 32)),
        lora_dropout=float(model_cfg.get("rewriter_lora", {}).get("dropout", 0.05)),
        lora_target_modules=tuple(model_cfg.get("rewriter_lora", {}).get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
    )
    reranker_class = (
        QwenCausalRerankerPolicy
        if str(model_cfg.get("reranker_architecture", "sequence_classifier")) == "causal_lm"
        else TorchConditionalRerankerPolicy
    )
    reranker_kwargs = {
        "model_name": model_cfg["reranker_model"],
        "reference_checkpoint": model_cfg.get("reranker_reference_checkpoint", ""),
        "cache_dir": model_cfg.get("cache_dir"),
        "prompt_dir": config.get("prompts", {}).get("directory"),
        "ranking_prompt_path": config.get("prompts", {}).get("qwen3_8b_reranker_prompt"),
        "live_prompt_reload": bool(config.get("prompts", {}).get("live_prompt_reload", True)),
    }
    if reranker_class is QwenCausalRerankerPolicy:
        reranker_kwargs.update(
            {
                "use_lora": bool(model_cfg.get("reranker_use_lora", True)),
                "lora_r": int(model_cfg.get("reranker_lora", {}).get("r", 8)),
                "lora_alpha": int(model_cfg.get("reranker_lora", {}).get("alpha", 16)),
                "lora_dropout": float(model_cfg.get("reranker_lora", {}).get("dropout", 0.05)),
                "lora_target_modules": tuple(
                    model_cfg.get("reranker_lora", {}).get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
                ),
            }
        )
    reranker = reranker_class(
        **reranker_kwargs,
    )
    rewriter.optimizer = torch.optim.AdamW(
        [parameter for parameter in rewriter._model.parameters() if parameter.requires_grad],
        lr=float(config.get("optimizer", {}).get("rewriter_lr", 5e-6)),
    )
    reranker.optimizer = torch.optim.AdamW(
        [parameter for parameter in reranker._model.parameters() if parameter.requires_grad],
        lr=float(config.get("optimizer", {}).get("reranker_lr", 5e-6)),
    )
    reader = TransformersProbabilityReader(
        model_cfg["reader_model"],
        cache_dir=model_cfg.get("cache_dir"),
        reader_language=config.get("prompts", {}).get("reader_language", "auto"),
        prompt_dir=config.get("prompts", {}).get("directory"),
    )
    from .retrieval import DenseFaissRetriever, JsonlLexicalRetriever

    retrieval_backend = str(retrieval_cfg.get("backend", "lexical")).lower()
    if retrieval_backend in {"dense", "dense_faiss", "faiss"}:
        retriever = DenseFaissRetriever(
            retrieval_cfg["corpus_file"],
            embedding_model=retrieval_cfg.get("embedding_model", model_cfg.get("similarity_model", "BAAI/bge-m3")),
            cache_dir=model_cfg.get("cache_dir"),
            top_k=int(retrieval_cfg.get("retrieval_top_k", retrieval_cfg.get("candidate_top_k", 20))),
            normalize_embeddings=bool(retrieval_cfg.get("normalize_embeddings", True)),
            rrf_k=int(retrieval_cfg.get("rrf_k", 60)),
        )
    else:
        retriever = JsonlLexicalRetriever(retrieval_cfg["corpus_file"])

    environment = RetrieveUniEnvironment(
        rewriter=rewriter,
        retriever=retriever,
        reranker=reranker,
        reader=reader,
        similarity=SentenceTransformerSimilarity(model_cfg.get("similarity_model", model_cfg["reranker_model"]), model_cfg.get("cache_dir")),
        candidate_top_k=int(retrieval_cfg.get("candidate_top_k", 100)),
        top_k=int(retrieval_cfg.get("evidence_top_k", 5)),
        reward_config=RewardConfig(**reward_cfg),
    )
    rows = read_jsonl(retrieval_cfg["dataset_file"])[:max_queries]
    requests = [(str(row["query"]), row.get("context", {}), str(row["gold_answer"])) for row in rows]
    results = []
    for step in range(steps):
        stats = run_environment_grpo(
            requests,
            environment=environment,
            current_log_prob=lambda rollout: current_joint_log_prob(rewriter, reranker, rollout),
            config=grpo_cfg,
            update_rewriter=rewriter.update_callback(
                clip_epsilon=grpo_cfg.clip_epsilon,
                kl_beta=grpo_cfg.kl_beta_rewriter,
            ),
            update_reranker=reranker.update_callback(
                clip_epsilon=grpo_cfg.clip_epsilon,
                kl_beta=grpo_cfg.kl_beta_reranker,
            ),
        )
        results.append({"step": step, "stats": stats})
        rewriter._model.save_pretrained(output_dir / "rewriter")
        rewriter._tokenizer.save_pretrained(output_dir / "rewriter")
        reranker._model.save_pretrained(output_dir / "reranker")
        reranker._tokenizer.save_pretrained(output_dir / "reranker")
    summary = {"config": str(config_path), "rows": len(rows), "steps": results, "prompt_hashes": prompt_hashes(prompt_dir=config.get("prompts", {}).get("directory"))}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict Retrieve-Uni GRPO with Transformers adapters.")
    parser.add_argument("--config", default="retrieve_uni/configs/retrieve_uni_gpu.yaml")
    parser.add_argument("--max-queries", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run_gpu(config_path=args.config, max_queries=args.max_queries, steps=args.steps), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
