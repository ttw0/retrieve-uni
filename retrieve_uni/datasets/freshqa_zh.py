"""Adapter for FreshQA-ZH normalized rows and multilingual source rows."""

from __future__ import annotations

from typing import Any
import random

from .base import DatasetAdapter, PreparedDataset, answer_values, read_rows, stable_id, unique_nonempty


class FreshQAZHAdapter(DatasetAdapter):
    name = "freshqa_zh"

    def __init__(self, *args: Any, paper_protocol: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.paper_protocol = paper_protocol

    def convert(self) -> PreparedDataset:
        prepared = PreparedDataset()
        self.load_corpus(prepared)
        for split, path in self.sources.items():
            for index, row in enumerate(read_rows(path), start=1):
                sample_id = str(row.get("id", row.get("question_id", stable_id("freshqa", split, index))))
                try:
                    self._convert_row(prepared, split, row, sample_id)
                except ValueError as exc:
                    prepared.skipped.append({"id": sample_id, "reason": str(exc)})
        if self.paper_protocol and list(self.sources) == ["train"]:
            self._paper_group_split(prepared)
        return prepared

    def _paper_group_split(self, prepared: PreparedDataset) -> None:
        """Keep connected evidence/source groups within one split (70/15/15)."""

        rows = list(prepared.splits["train"])
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
            source = metadata.get("source_urls") or metadata.get("source") or metadata.get("evidence_group")
            evidence = tuple(sorted(row.get("evidence", [])))
            key = str(source or evidence or row["id"])
            groups.setdefault(key, []).append(row)
        ordered = list(groups.values())
        random.Random(self.seed).shuffle(ordered)
        total = sum(len(group) for group in ordered)
        targets = {"train": total * 0.70, "dev": total * 0.15, "test": total * 0.15}
        split_rows = {"train": [], "dev": [], "test": []}
        for group in ordered:
            current = min(split_rows, key=lambda split: len(split) / max(targets[split], 1.0))
            split_rows[current].extend(group)
        prepared.splits = split_rows
        prepared.metadata.update(
            {
                "split_protocol": "freshqa_zh_connected_source_evidence_groups",
                "split_ratios": {"train": 0.7, "dev": 0.15, "test": 0.15},
                "blind_test": True,
                "rrf": {"original_language_top_k": 100, "faithful_english_top_k": 100},
            }
        )

    def _convert_row(self, prepared: PreparedDataset, split: str, row: dict[str, Any], sample_id: str) -> None:
        query = first_text(
            row,
            "query",
            "question_zh",
            "chinese_question",
            "question",
            "translated_question",
        )
        answers = answer_values(row.get("all_answers", []))
        if not answers:
            answers = answer_values(row.get("gold_answer", row.get("answer", row.get("answers", []))))
        if not query or not answers:
            raise ValueError("missing Chinese question or answer")

        evidence = unique_nonempty(row.get("evidence", []))
        if evidence and all(doc_id in prepared.corpus for doc_id in evidence):
            pass
        else:
            evidence = self._embedded_documents(prepared, row, sample_id, answers)
        if not evidence:
            raise ValueError("no usable evidence source; gold-answer fallback documents are forbidden")
        metadata = dict(row.get("metadata", {})) if isinstance(row.get("metadata"), dict) else {}
        for key in ("false_premise", "num_hops", "fact_type", "freshqa_split", "source_urls"):
            if key in row:
                metadata[key] = row[key]
        prepared.add_sample(
            split,
            sample_id=sample_id,
            query=query,
            answers=answers,
            evidence=evidence,
            metadata=metadata,
        )

    def _embedded_documents(
        self,
        prepared: PreparedDataset,
        row: dict[str, Any],
        sample_id: str,
        answers: list[str],
    ) -> list[str]:
        values = row.get("documents", row.get("contexts", row.get("sources", row.get("source", []))))
        if isinstance(values, (str, dict)):
            values = [values]
        evidence = []
        for index, item in enumerate(values if isinstance(values, list) else []):
            if isinstance(item, str):
                text, title, doc_id = item, "", stable_id("freshqa_doc", sample_id, index, item)
            elif isinstance(item, dict):
                text = str(item.get("text", item.get("content", item.get("snippet", ""))))
                title = str(item.get("title", ""))
                doc_id = str(item.get("doc_id", item.get("id", stable_id("freshqa_doc", sample_id, index, text))))
            else:
                continue
            if not text.strip():
                continue
            normalized = text.lower()
            if not any(answer.lower() in normalized for answer in answers):
                continue
            evidence.append(prepared.add_document(doc_id=doc_id, text=text, title=title, source_sample_id=sample_id))
        return evidence


def first_text(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for language in ("zh", "zh-cn", "Chinese", "text"):
                item = value.get(language)
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return ""
