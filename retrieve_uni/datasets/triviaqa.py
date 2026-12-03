"""Adapter for TriviaQA unfiltered/web/wiki and canonical context rows."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import DatasetAdapter, PreparedDataset, answer_values, read_rows, stable_id, unique_nonempty


class TriviaQAAdapter(DatasetAdapter):
    name = "triviaqa"

    def convert(self) -> PreparedDataset:
        prepared = PreparedDataset()
        self.load_corpus(prepared)
        for split, path in self.sources.items():
            for index, row in enumerate(read_rows(path), start=1):
                sample_id = str(get_any(row, "question_id", "QuestionId", "id") or stable_id("trivia", split, index))
                try:
                    query = str(get_any(row, "question", "Question", "query") or "").strip()
                    answers = answer_values(get_any(row, "answer", "Answer", "answers") or [])
                    evidence = self._evidence(prepared, row, sample_id, answers)
                    if not query or not answers or not evidence:
                        raise ValueError("missing question, answer aliases, or answer-bearing evidence")
                    prepared.add_sample(
                        split,
                        sample_id=sample_id,
                        query=query,
                        answers=answers,
                        evidence=evidence,
                        metadata={"source_format": "triviaqa"},
                    )
                except ValueError as exc:
                    prepared.skipped.append({"id": sample_id, "reason": str(exc)})
        return prepared

    def _evidence(
        self,
        prepared: PreparedDataset,
        row: dict[str, Any],
        sample_id: str,
        answers: Sequence[str],
    ) -> list[str]:
        existing = unique_nonempty(row.get("evidence", []))
        if existing and all(doc_id in prepared.corpus for doc_id in existing):
            return existing
        items = []
        for key in ("entity_pages", "EntityPages", "search_results", "SearchResults", "contexts", "documents", "ctxs"):
            value = row.get(key, [])
            if isinstance(value, Mapping):
                value = transpose_mapping(value)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                items.extend(value)
        evidence = []
        for index, item in enumerate(items):
            if isinstance(item, str):
                text, title, doc_id = item, "", stable_id("trivia_doc", sample_id, index, item)
            elif isinstance(item, Mapping):
                text = first_value(item, "wiki_context", "WikiContext", "search_context", "SearchContext", "text", "context", "passage")
                title = first_value(item, "title", "Title", "filename", "Filename", "url", "Url")
                doc_id = str(get_any(item, "doc_id", "id", "Filename") or stable_id("trivia_doc", sample_id, index, title, text))
            else:
                continue
            if not text or not any(alias.lower() in text.lower() for alias in answers):
                continue
            evidence.append(prepared.add_document(doc_id=doc_id, text=text, title=title, source_sample_id=sample_id))
        return unique_nonempty(evidence)


def transpose_mapping(value: Mapping[str, Any]) -> list[dict[str, Any]]:
    list_values = {key: item for key, item in value.items() if isinstance(item, Sequence) and not isinstance(item, str)}
    if not list_values:
        return [dict(value)]
    length = max(len(item) for item in list_values.values())
    return [
        {key: (item[index] if isinstance(item, Sequence) and not isinstance(item, str) and index < len(item) else item) for key, item in value.items()}
        for index in range(length)
    ]


def first_value(row: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def get_any(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None
