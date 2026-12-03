"""Paper appendix evaluation metrics and a JSONL evaluation helper."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


def hit_at_k(ranked_doc_ids: Sequence[str], gold_doc_ids: Iterable[str], k: int = 5) -> float:
    gold = {str(value) for value in gold_doc_ids}
    return float(bool(gold.intersection(str(value) for value in ranked_doc_ids[:k])))


def reciprocal_rank(ranked_doc_ids: Sequence[str], gold_doc_ids: Iterable[str], k: int = 10) -> float:
    gold = {str(value) for value in gold_doc_ids}
    for index, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if str(doc_id) in gold:
            return 1.0 / index
    return 0.0


def ndcg_at_k(ranked_doc_ids: Sequence[str], gold_doc_ids: Iterable[str], k: int = 10) -> float:
    gold = {str(value) for value in gold_doc_ids}
    gains = [1.0 if str(doc_id) in gold else 0.0 for doc_id in ranked_doc_ids[:k]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def evaluate_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {"answer_accuracy": 0.0, "hit_at_5": 0.0, "mrr_at_10": 0.0, "ndcg_at_10": 0.0}
    answer_hits = [float(row.get("answer_equivalent", row.get("answer_accuracy", 0.0))) for row in rows]
    return {
        "answer_accuracy": sum(answer_hits) / len(rows),
        "hit_at_5": sum(hit_at_k(row.get("ranked_doc_ids", row.get("reranked_doc_ids", [])), row.get("evidence", []), 5) for row in rows) / len(rows),
        "mrr_at_10": sum(reciprocal_rank(row.get("ranked_doc_ids", row.get("reranked_doc_ids", [])), row.get("evidence", []), 10) for row in rows) / len(rows),
        "ndcg_at_10": sum(ndcg_at_k(row.get("ranked_doc_ids", row.get("reranked_doc_ids", [])), row.get("evidence", []), 10) for row in rows) / len(rows),
    }
