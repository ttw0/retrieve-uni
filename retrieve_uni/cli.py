"""Command-line entry point for the paper-aligned adapters."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .pipeline import paper_stage_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve-Uni reproducible project entry points")
    parser.add_argument("command", choices=["map", "smoke", "validate-config"])
    parser.add_argument("--config", default="retrieve_uni/configs/retrieve_uni_toy.yaml")
    parser.add_argument("--output-dir", default="retrieve_uni_runs/toy")
    parser.add_argument("--group-size", type=int, default=4)
    args = parser.parse_args()
    if args.command == "map":
        print(json.dumps(paper_stage_map(), ensure_ascii=False, indent=2))
    elif args.command == "smoke":
        from .smoke import run_smoke

        print(json.dumps(run_smoke(output_dir=args.output_dir, group_size=args.group_size), ensure_ascii=False, indent=2))
    elif args.command == "validate-config":
        print(json.dumps(validate_config(args.config), ensure_ascii=False, indent=2))


def validate_config(path: str) -> dict[str, object]:
    """Validate the minimum reproducibility contract for a YAML config."""

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Config validation requires pyyaml; install retrieve_uni/requirements.txt") from exc
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    required = ["run", "grpo", "retrieval", "reward", "prompts", "backend"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"config missing required sections: {missing}")
    grpo = payload["grpo"]
    if int(grpo.get("group_size", 0)) < 2:
        raise ValueError("grpo.group_size must be >= 2")
    if not 0.0 < float(grpo.get("clip_epsilon", 0.0)) < 1.0:
        raise ValueError("grpo.clip_epsilon must be in (0, 1)")
    prompt_dir = Path(str(payload["prompts"].get("directory", "retrieve_uni/prompts")))
    prompt_files = [
        prompt_dir / "rewriter_system_default.txt",
        prompt_dir / "reader_system_zh.txt",
        prompt_dir / "reader_system_en.txt",
        prompt_dir / "no_evidence_reader_system.txt",
        prompt_dir / "reranker_system.txt",
        prompt_dir / "evaluator_system.txt",
    ]
    if str(payload["prompts"].get("rewriter_profile", "default")) == "paper_appendix":
        prompt_files.extend(
            [
                prompt_dir / "rewriter_system_paper_appendix.txt",
                prompt_dir / "rewriter_user_paper.txt",
                prompt_dir / "rewriter_assistant_paper.txt",
            ]
        )
    if str(payload["prompts"].get("reader_language", "auto")) == "zh":
        # The regular reader prompt remains supported for legacy runs; the
        # paper prompt is checked when a paper protocol is selected below.
        prompt_files.extend(
            [
                prompt_dir / "reader_system_zh.txt",
                prompt_dir / "no_evidence_reader_system_zh.txt",
                prompt_dir / "reader_user_zh_paper.txt",
            ]
        )
    if payload.get("protocol", {}).get("name", "").endswith("_grpo_reference"):
        prompt_files.extend(
            [
                prompt_dir / "reader_system_zh_paper.txt",
                prompt_dir / "evaluator_zh_paper.txt",
                prompt_dir / "evaluator_user_zh_paper.txt",
            ]
        )
    live_prompt_value = payload.get("prompts", {}).get("qwen3_8b_reranker_prompt")
    if live_prompt_value:
        prompt_files.append(Path(str(live_prompt_value)))
    missing_prompts = [str(path) for path in prompt_files if not path.exists()]
    if missing_prompts:
        raise ValueError(f"prompt resources missing: {missing_prompts}")
    prompt_hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in prompt_files
    }
    protocol = payload.get("protocol", {})
    if protocol.get("name", "").startswith("appendix_"):
        if payload.get("models", {}).get("rewriter_base_model") != "Qwen/Qwen3-8B-Base":
            raise ValueError("appendix protocol requires Qwen/Qwen3-8B-Base rewriter")
        if payload.get("models", {}).get("reranker_model") != "Qwen/Qwen3-8B-Base":
            raise ValueError("appendix protocol requires Qwen/Qwen3-8B-Base reranker")
        if payload.get("reward", {}).get("accuracy_weight") != 0.6 or payload.get("reward", {}).get("information_gain_weight") != 0.4:
            raise ValueError("appendix protocol requires reward weights accuracy=0.6 and information_gain=0.4")
    return {
        "config": str(config_path),
        "valid": True,
        "backend": payload["backend"],
        "required_sections": required,
        "prompt_hashes": prompt_hashes,
        "protocol": protocol,
    }


if __name__ == "__main__":
    main()
