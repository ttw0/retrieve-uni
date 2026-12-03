"""Canonical data contract, I/O, splitting, and validation."""

from __future__ import annotations

import hashlib
import json
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SPLITS = ("train", "dev", "test")


@dataclass
class PreparedDataset:
    splits: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: {name: [] for name in SPLITS})
    corpus: dict[str, dict[str, Any]] = field(default_factory=dict)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_document(self, *, doc_id: str, text: str, title: str = "", **metadata: Any) -> str:
        doc_id = str(doc_id).strip() or stable_id("doc", title, text)
        text = str(text).strip()
        if not text:
            raise ValueError("document text must not be empty")
        row = {"doc_id": doc_id, "title": str(title), "text": text, **metadata}
        current = self.corpus.get(doc_id)
        if current is not None and (current["text"] != text or current.get("title", "") != str(title)):
            doc_id = stable_id(doc_id, title, text)
            row["doc_id"] = doc_id
        self.corpus.setdefault(doc_id, row)
        return doc_id

    def add_sample(
        self,
        split: str,
        *,
        sample_id: str,
        query: str,
        answers: Sequence[str],
        evidence: Sequence[str],
        context: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        split = canonical_split(split)
        clean_answers = unique_nonempty(answers)
        clean_evidence = unique_nonempty(evidence)
        if not str(query).strip() or not clean_answers or not clean_evidence:
            raise ValueError("sample requires query, answer, and evidence")
        row = {
            "id": str(sample_id).strip() or stable_id(split, query, clean_answers[0]),
            "query": str(query).strip(),
            "gold_answer": clean_answers[0],
            "all_answers": clean_answers,
            "evidence": clean_evidence,
        }
        if context:
            row["context"] = dict(context)
        if metadata:
            row["metadata"] = dict(metadata)
        self.splits[split].append(row)


class DatasetAdapter(ABC):
    name = "dataset"

    def __init__(self, *, sources: Mapping[str, str | Path], corpus_path: str | Path = "", seed: int = 20260825) -> None:
        self.sources = {canonical_split(key): Path(value) for key, value in sources.items()}
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.seed = seed

    @abstractmethod
    def convert(self) -> PreparedDataset:
        raise NotImplementedError

    def prepare(self, output_root: str | Path) -> dict[str, Any]:
        prepared = self.convert()
        ensure_missing_splits(prepared, seed=self.seed)
        validation = validate_prepared(prepared)
        output = Path(output_root)
        output.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            write_jsonl(output / f"{split}.jsonl", prepared.splits[split])
        write_jsonl(output / "corpus.jsonl", sorted(prepared.corpus.values(), key=lambda row: row["doc_id"]))
        report = {
            "dataset": self.name,
            "sources": {key: str(value) for key, value in self.sources.items()},
            "corpus_source": str(self.corpus_path or ""),
            "seed": self.seed,
            "rows": {split: len(prepared.splits[split]) for split in SPLITS},
            "corpus_rows": len(prepared.corpus),
            "skipped_rows": len(prepared.skipped),
            "skipped": prepared.skipped[:100],
            "metadata": prepared.metadata,
            "validation": validation,
        }
        (output / "adapter_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def load_corpus(self, prepared: PreparedDataset) -> None:
        if not self.corpus_path:
            return
        for row in read_rows(self.corpus_path):
            doc_id = str(row.get("doc_id", row.get("id", "")))
            text = str(row.get("text", row.get("contents", row.get("context", ""))))
            if doc_id and text:
                prepared.add_document(doc_id=doc_id, text=text, title=str(row.get("title", "")), source="external")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json" or text.startswith("["):
        value = json.loads(text)
        if isinstance(value, dict):
            for key in ("data", "Data", "examples", "Examples", "rows"):
                if isinstance(value.get(key), list):
                    value = value[key]
                    break
        if not isinstance(value, list):
            raise ValueError(f"JSON source must contain a list: {path}")
        return [dict(row) for row in value]
    rows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row must be object at {path}:{line_number}")
        rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def ensure_missing_splits(prepared: PreparedDataset, *, seed: int) -> None:
    populated = [split for split in SPLITS if prepared.splits[split]]
    if populated != ["train"] or len(prepared.splits["train"]) < 3:
        return
    rows = list(prepared.splits["train"])
    random.Random(seed).shuffle(rows)
    train_count = max(1, int(len(rows) * 0.8))
    dev_count = max(1, int(len(rows) * 0.1))
    if train_count + dev_count >= len(rows):
        train_count, dev_count = len(rows) - 2, 1
    prepared.splits["train"] = rows[:train_count]
    prepared.splits["dev"] = rows[train_count : train_count + dev_count]
    prepared.splits["test"] = rows[train_count + dev_count :]
    prepared.metadata["generated_split"] = "deterministic_80_10_10"


def validate_prepared(prepared: PreparedDataset) -> dict[str, Any]:
    errors = []
    seen_ids: dict[str, str] = {}
    seen_queries: dict[str, str] = {}
    for split in SPLITS:
        for row in prepared.splits[split]:
            sample_id = str(row["id"])
            query_key = normalize_text(str(row["query"]))
            if sample_id in seen_ids:
                errors.append(f"sample id {sample_id} appears in {seen_ids[sample_id]} and {split}")
            if query_key in seen_queries and seen_queries[query_key] != split:
                errors.append(f"normalized query appears in {seen_queries[query_key]} and {split}: {row['query']}")
            seen_ids[sample_id] = split
            seen_queries[query_key] = split
            missing = [doc_id for doc_id in row.get("evidence", []) if doc_id not in prepared.corpus]
            if missing:
                errors.append(f"sample {sample_id} references missing evidence {missing}")
    if errors:
        raise ValueError("; ".join(errors[:20]))
    return {"ok": True, "sample_ids": len(seen_ids), "corpus_ids": len(prepared.corpus), "errors": []}


def canonical_split(value: str) -> str:
    normalized = str(value).lower().strip()
    aliases = {"validation": "dev", "val": "dev", "eval": "dev", "blind": "test"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in SPLITS:
        raise ValueError(f"unsupported split {value!r}; expected train/dev/test")
    return normalized


def unique_nonempty(values: Iterable[Any]) -> list[str]:
    if isinstance(values, (str, bytes)):
        values = [values]
    result = []
    for value in values:
        item = str(value).strip()
        if item and item not in result:
            result.append(item)
    return result


def stable_id(prefix: str, *values: Any) -> str:
    digest = hashlib.sha256("\n".join(str(value) for value in values).encode()).hexdigest()[:16]
    return f"{prefix}_{digest}"


def normalize_text(value: str) -> str:
    return re.sub(r"\W+", "", value.lower(), flags=re.UNICODE)


def answer_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return unique_nonempty([value])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return unique_nonempty(value)
    if isinstance(value, Mapping):
        collected = []
        normalized_mapping = {str(key).lower(): item for key, item in value.items()}
        for key in ("value", "text", "aliases", "normalized_value", "normalizedvalue", "normalized_aliases", "normalizedaliases"):
            item = normalized_mapping.get(key)
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                collected.extend(item)
            elif item is not None:
                collected.append(item)
        return unique_nonempty(collected)
    return []
