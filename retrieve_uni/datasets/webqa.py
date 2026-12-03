"""Adapter for Anil99/Chinese WebQA and canonical WebQA JSONL."""

from __future__ import annotations

from typing import Any
import random

from .base import DatasetAdapter, PreparedDataset, answer_values, read_rows, stable_id, unique_nonempty


class WebQAAdapter(DatasetAdapter):
    name = "webqa"

    def __init__(self, *args: Any, source_prefix: str = "Q_TRN", paper_protocol: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.source_prefix = source_prefix
        self.paper_protocol = paper_protocol

    def convert(self) -> PreparedDataset:
        prepared = PreparedDataset(metadata={"source_prefix": self.source_prefix})
        self.load_corpus(prepared)
        for split, path in self.sources.items():
            for index, row in enumerate(read_rows(path), start=1):
                sample_id = str(row.get("id", f"{split}_{index}"))
                if self.source_prefix and not sample_id.startswith(self.source_prefix):
                    prepared.skipped.append({"id": sample_id, "reason": "source_prefix"})
                    continue
                try:
                    if "query" in row and "gold_answer" in row:
                        self._canonical_row(prepared, split, row, sample_id)
                    else:
                        self._raw_row(prepared, split, row, sample_id)
                except ValueError as exc:
                    prepared.skipped.append({"id": sample_id, "reason": str(exc)})
        if self.paper_protocol and list(self.sources) == ["train"]:
            self._paper_split(prepared)
        return prepared

    def _paper_split(self, prepared: PreparedDataset) -> None:
        """Apply the appendix's deduplicated evidence-stratified 80/10/10 split."""

        rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for row in prepared.splits["train"]:
            key = (normalize_key(row["query"]), normalize_key(row["gold_answer"]))
            rows_by_key.setdefault(key, row)
        strata: dict[int, list[dict[str, Any]]] = {}
        for row in rows_by_key.values():
            strata.setdefault(len(row.get("evidence", [])), []).append(row)
        split_rows = {"train": [], "dev": [], "test": []}
        reference_seeds = (20260510, 20260515, 20260520, 20260525, 20260530)
        for index, evidence_count in enumerate(sorted(strata)):
            rows = list(strata[evidence_count])
            random.Random(reference_seeds[index % len(reference_seeds)]).shuffle(rows)
            n = len(rows)
            train_end = max(1, int(n * 0.8))
            dev_end = min(n - 1, train_end + max(1, int(n * 0.1))) if n > 2 else train_end
            split_rows["train"].extend(rows[:train_end])
            split_rows["dev"].extend(rows[train_end:dev_end])
            split_rows["test"].extend(rows[dev_end:])
        prepared.splits = split_rows
        prepared.metadata.update(
            {
                "split_protocol": "webqa_qtrn_dedup_evidence_stratified",
                "split_ratios": {"train": 0.8, "dev": 0.1, "test": 0.1},
                "split_seeds": list(reference_seeds),
                "q_ann_val_excluded": True,
            }
        )
    def _canonical_row(self, prepared: PreparedDataset, split: str, row: dict[str, Any], sample_id: str) -> None:
        answers = answer_values(row.get("all_answers", [])) or [str(row["gold_answer"])]
        if str(row["gold_answer"]) not in answers:
            answers.insert(0, str(row["gold_answer"]))
        evidence = unique_nonempty(row.get("evidence", []))
        embedded = row.get("documents", row.get("contexts", []))
        for index, item in enumerate(embedded if isinstance(embedded, list) else []):
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id", item.get("id", stable_id(sample_id, index))))
            prepared.add_document(doc_id=doc_id, title=str(item.get("title", "")), text=str(item.get("text", "")))
        if any(doc_id not in prepared.corpus for doc_id in evidence):
            raise ValueError("canonical evidence missing from corpus; provide --corpus or embedded documents")
        prepared.add_sample(
            split,
            sample_id=sample_id,
            query=str(row["query"]),
            answers=answers,
            evidence=evidence,
            context=row.get("context"),
            metadata=row.get("metadata"),
        )

    def _raw_row(self, prepared: PreparedDataset, split: str, row: dict[str, Any], sample_id: str) -> None:
        question = str(row.get("question", "")).strip()
        evidences = row.get("evidences", {})
        if not question or not isinstance(evidences, dict):
            raise ValueError("raw row requires question and evidences object")
        positive_docs = []
        answers = []
        for raw_doc_id, item in evidences.items():
            if not isinstance(item, dict):
                continue
            text = str(item.get("evidence", item.get("text", ""))).strip()
            if not text:
                continue
            values = [value for value in answer_values(item.get("answer", [])) if value.lower() != "no_answer"]
            doc_id = prepared.add_document(
                doc_id=str(raw_doc_id),
                text=text,
                title=str(item.get("title", "")),
                source_sample_id=sample_id,
            )
            if values:
                positive_docs.append(doc_id)
                answers.extend(values)
        if not positive_docs or not answers:
            raise ValueError("no positive evidence/answer")
        prepared.add_sample(
            split,
            sample_id=sample_id,
            query=question,
            answers=answers,
            evidence=positive_docs,
            metadata={"source_format": "anil99_webqa"},
        )


def normalize_key(value: Any) -> str:
    return "".join(str(value).lower().split())
