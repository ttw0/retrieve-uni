"""Adapter for HotpotQA distractor/fullwiki JSON and HF row formats."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .base import DatasetAdapter, PreparedDataset, answer_values, read_rows, stable_id, unique_nonempty


class HotpotQAAdapter(DatasetAdapter):
    name = "hotpotqa"

    def convert(self) -> PreparedDataset:
        prepared = PreparedDataset()
        self.load_corpus(prepared)
        for split, path in self.sources.items():
            for index, row in enumerate(read_rows(path), start=1):
                sample_id = str(row.get("_id", row.get("id", stable_id("hotpot", split, index))))
                try:
                    query = str(row.get("question", row.get("query", ""))).strip()
                    answers = answer_values(row.get("answer", row.get("answers", [])))
                    documents = hotpot_contexts(row.get("context", row.get("contexts", [])))
                    support_titles = supporting_titles(row.get("supporting_facts", []))
                    evidence = []
                    for title, sentences in documents:
                        text = " ".join(sentences).strip()
                        if not text:
                            continue
                        doc_id = prepared.add_document(
                            doc_id=stable_id("hotpot_doc", title, text),
                            title=title,
                            text=text,
                            source_sample_id=sample_id,
                        )
                        if title in support_titles:
                            evidence.append(doc_id)
                    if not query or not answers or not evidence:
                        raise ValueError("missing question, answer, context, or supporting facts")
                    prepared.add_sample(
                        split,
                        sample_id=sample_id,
                        query=query,
                        answers=answers,
                        evidence=evidence,
                        metadata={
                            "type": row.get("type", ""),
                            "level": row.get("level", ""),
                            "supporting_titles": sorted(support_titles),
                        },
                    )
                except ValueError as exc:
                    prepared.skipped.append({"id": sample_id, "reason": str(exc)})
        return prepared


def hotpot_contexts(value: Any) -> list[tuple[str, list[str]]]:
    if isinstance(value, Mapping):
        titles = value.get("title", [])
        sentences = value.get("sentences", [])
        if isinstance(titles, Sequence) and isinstance(sentences, Sequence):
            return [
                (str(title), [str(sentence) for sentence in sentence_group])
                for title, sentence_group in zip(titles, sentences)
            ]
    result = []
    for item in value if isinstance(value, Sequence) and not isinstance(value, str) else []:
        if isinstance(item, Mapping):
            title = str(item.get("title", ""))
            sentences = item.get("sentences", item.get("text", []))
        elif isinstance(item, Sequence) and len(item) >= 2:
            title, sentences = str(item[0]), item[1]
        else:
            continue
        if isinstance(sentences, str):
            sentences = [sentences]
        result.append((title, [str(sentence) for sentence in sentences]))
    return result


def supporting_titles(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        titles = value.get("title", [])
        if isinstance(titles, str):
            return {titles}
        return {str(title) for title in titles} if isinstance(titles, Sequence) else set()
    result = set()
    for item in value if isinstance(value, Sequence) and not isinstance(value, str) else []:
        if isinstance(item, Mapping):
            result.add(str(item.get("title", "")))
        elif isinstance(item, Sequence) and item:
            result.add(str(item[0]))
    return {title for title in result if title}
