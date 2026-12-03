"""Versioned prompt resource loader for reproducible runs."""

from __future__ import annotations

import hashlib
from pathlib import Path


PROMPT_DIR = Path(__file__).with_name("prompts")
PROMPT_FILES = {
    "default": "rewriter_system_default.txt",
    "paper_appendix": "rewriter_system_paper_appendix.txt",
    "rewriter_user_paper": "rewriter_user_paper.txt",
    "rewriter_assistant_paper": "rewriter_assistant_paper.txt",
    "english_corpus": "rewriter_system_english_corpus.txt",
    "english_corpus_translate": "rewriter_system_english_translate.txt",
    "reader_zh": "reader_system_zh.txt",
    "reader_zh_paper": "reader_system_zh_paper.txt",
    "reader_user_zh_paper": "reader_user_zh_paper.txt",
    "reader_en": "reader_system_en.txt",
    "no_evidence_reader": "no_evidence_reader_system.txt",
    "no_evidence_reader_zh": "no_evidence_reader_system_zh.txt",
    "reranker": "reranker_system.txt",
    "evaluator": "evaluator_system.txt",
    "evaluator_zh": "evaluator_zh.txt",
    "evaluator_zh_paper": "evaluator_zh_paper.txt",
    "evaluator_user_zh_paper": "evaluator_user_zh_paper.txt",
    "evaluator_en": "evaluator_en.txt",
    "rewrite_faithfulness": "rewrite_faithfulness_system.txt",
    "candidate_mining_faithful": "candidate_mining_faithful_system.txt",
    "direct_answer_zh": "direct_answer_zh.txt",
    "direct_answer_en": "direct_answer_en.txt",
}


def load_prompt(name: str, *, prompt_dir: str | Path | None = None) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if key not in PROMPT_FILES:
        raise KeyError(f"Unknown prompt {name!r}; expected one of {sorted(PROMPT_FILES)}")
    path = Path(prompt_dir) if prompt_dir else PROMPT_DIR
    prompt_path = path / PROMPT_FILES[key]
    if not prompt_path.exists():
        raise FileNotFoundError(prompt_path)
    return prompt_path.read_text(encoding="utf-8").strip()


def prompt_hashes(*, prompt_dir: str | Path | None = None) -> dict[str, str]:
    path = Path(prompt_dir) if prompt_dir else PROMPT_DIR
    hashes = {
        name: hashlib.sha256((path / filename).read_bytes()).hexdigest()
        for name, filename in PROMPT_FILES.items()
        if (path / filename).exists()
    }
    live_path = path / "qwen3_8b_reranker_prompts" / "system.txt"
    if live_path.exists():
        hashes["qwen3_8b_reranker_live"] = hashlib.sha256(live_path.read_bytes()).hexdigest()
    return hashes
