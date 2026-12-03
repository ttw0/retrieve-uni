"""Adapter for Natural Questions, NQ-Open-with-contexts, and DPR NQ rows."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import DatasetAdapter, PreparedDataset, answer_values, read_rows, stable_id, unique_nonempty


class NaturalQuestionsAdapter(DatasetAdapter):
    name = "natural_questions"

    def convert(self) -> PreparedDataset:
        prepared = PreparedDataset()
        self.load_corpus(prepared)
        for split, path in self.sources.items():
            for index, row in enumerate(read_rows(path), start=1):
                sample_id = str(row.get("id", row.get("example_id", stable_id("nq", split, index))))
                try:
                    query = question_text(row.get("question", row.get("query", "")))
                    answers = nq_answers(row)
                    evidence = self._contexts(prepared, row, sample_id, answers)
                    if not query or not answers or not evidence:
                        raise ValueError("missing question, answer, or grounded evidence")
                    prepared.add_sample(
                        split,
                        sample_id=sample_id,
                        query=query,
                        answers=answers,
                        evidence=evidence,
                        metadata={"source_format": detect_format(row)},
                    )
                except ValueError as exc:
                    prepared.skipped.append({"id": sample_id, "reason": str(exc)})
        return prepared

    def _contexts(
        self,
        prepared: PreparedDataset,
        row: dict[str, Any],
        sample_id: str,
        answers: Sequence[str],
    ) -> list[str]:
        evidence = unique_nonempty(row.get("evidence", []))
        if evidence and all(doc_id in prepared.corpus for doc_id in evidence):
            return evidence
        positives = row.get("positive_ctxs", row.get("positive_contexts", []))
        if positives:
            return add_contexts(prepared, positives, sample_id, answers, require_answer=False)
        contexts = row.get("ctxs", row.get("contexts", []))
        if contexts:
            return add_contexts(prepared, contexts, sample_id, answers, require_answer=True)
        document = row.get("document")
        if isinstance(document, dict):
            text = document_text(document)
            if text:
                doc_id = prepared.add_document(
                    doc_id=str(document.get("id", stable_id("nq_doc", sample_id, text))),
                    text=text,
                    title=str(document.get("title", "")),
                    source_sample_id=sample_id,
                )
                return [doc_id] if any(answer.lower() in text.lower() for answer in answers) else []
        return []


def nq_answers(row: Mapping[str, Any]) -> list[str]:
    direct = answer_values(row.get("answers", row.get("answer", [])))
    if direct:
        return direct
    annotations = row.get("annotations", [])
    if isinstance(annotations, Mapping):
        annotations = [annotations]
    result = []
    for annotation in annotations if isinstance(annotations, Sequence) else []:
        if not isinstance(annotation, Mapping):
            continue
        result.extend(answer_values(annotation.get("short_answers", [])))
        yes_no = str(annotation.get("yes_no_answer", "")).strip().lower()
        if yes_no in {"yes", "no"}:
            result.append(yes_no)
    return unique_nonempty(result)


def add_contexts(
    prepared: PreparedDataset,
    contexts: Any,
    sample_id: str,
    answers: Sequence[str],
    *,
    require_answer: bool,
) -> list[str]:
    evidence = []
    for index, item in enumerate(contexts if isinstance(contexts, Sequence) and not isinstance(contexts, str) else []):
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("text", item.get("passage", item.get("context", "")))).strip()
        if not text or (require_answer and not any(answer.lower() in text.lower() for answer in answers)):
            continue
        doc_id = str(item.get("passage_id", item.get("doc_id", item.get("id", stable_id("nq_doc", sample_id, index, text)))))
        evidence.append(
            prepared.add_document(doc_id=doc_id, text=text, title=str(item.get("title", "")), source_sample_id=sample_id)
        )
    return evidence


def question_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return str(value.get("text", value.get("question", ""))).strip()
    return ""


def document_text(document: Mapping[str, Any]) -> str:
    text = document.get("text", document.get("tokens", ""))
    if isinstance(text, str):
        return text.strip()
    if isinstance(text, Mapping):
        values = text.get("token", text.get("tokens", []))
        if isinstance(values, Sequence):
            return " ".join(str(value) for value in values)
    if isinstance(text, Sequence):
        return " ".join(str(value) for value in text)
    return ""


def detect_format(row: Mapping[str, Any]) -> str:
    if "positive_ctxs" in row:
        return "dpr"
    if "annotations" in row and "document" in row:
        return "natural_questions"
    return "nq_open_contexts"
