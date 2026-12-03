from __future__ import annotations

import json

from retrieve_uni.datasets.freshqa_zh import FreshQAZHAdapter
from retrieve_uni.datasets.hotpotqa import HotpotQAAdapter
from retrieve_uni.datasets.natural_questions import NaturalQuestionsAdapter
from retrieve_uni.datasets.triviaqa import TriviaQAAdapter
from retrieve_uni.datasets.webqa import WebQAAdapter


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_webqa_adapter_converts_anil99_evidences(tmp_path) -> None:
    source = tmp_path / "webqa.jsonl"
    write_jsonl(
        source,
        [
            {
                "id": "Q_TRN_1",
                "question": "Who wrote the work?",
                "evidences": {
                    "doc-1": {"evidence": "Chen Tianhua wrote the work.", "answer": ["Chen Tianhua"]},
                    "doc-2": {"evidence": "Distractor", "answer": ["no_answer"]},
                },
            }
        ],
    )
    prepared = WebQAAdapter(sources={"train": source}).convert()
    assert prepared.splits["train"][0]["evidence"] == ["doc-1"]
    assert prepared.splits["train"][0]["all_answers"] == ["Chen Tianhua"]
    assert len(prepared.corpus) == 2


def test_freshqa_adapter_uses_canonical_corpus_and_aliases(tmp_path) -> None:
    source, corpus = tmp_path / "fresh.jsonl", tmp_path / "corpus.jsonl"
    write_jsonl(
        source,
        [{"id": "f1", "query": "答案是什么？", "gold_answer": "答案", "all_answers": ["答案", "Answer"], "evidence": ["d1"]}],
    )
    write_jsonl(corpus, [{"doc_id": "d1", "text": "证据明确给出答案。", "title": "来源"}])
    prepared = FreshQAZHAdapter(sources={"train": source}, corpus_path=corpus).convert()
    assert prepared.splits["train"][0]["all_answers"] == ["答案", "Answer"]
    assert prepared.corpus["d1"]["title"] == "来源"


def test_nq_adapter_supports_dpr_positive_contexts(tmp_path) -> None:
    source = tmp_path / "nq.jsonl"
    write_jsonl(
        source,
        [
            {
                "id": "nq1",
                "question": "Who wrote Hamlet?",
                "answers": ["William Shakespeare", "Shakespeare"],
                "positive_ctxs": [{"passage_id": "nq-doc", "title": "Hamlet", "text": "Hamlet was written by William Shakespeare."}],
            }
        ],
    )
    prepared = NaturalQuestionsAdapter(sources={"train": source}).convert()
    assert prepared.splits["train"][0]["evidence"] == ["nq-doc"]
    assert prepared.splits["train"][0]["metadata"]["source_format"] == "dpr"


def test_triviaqa_adapter_extracts_aliases_and_entity_pages(tmp_path) -> None:
    source = tmp_path / "trivia.jsonl"
    write_jsonl(
        source,
        [
            {
                "QuestionId": "t1",
                "Question": "Who wrote Hamlet?",
                "Answer": {"Value": "William Shakespeare", "Aliases": ["Shakespeare"]},
                "EntityPages": [{"Title": "Hamlet", "WikiContext": "Hamlet is a tragedy written by William Shakespeare."}],
            }
        ],
    )
    prepared = TriviaQAAdapter(sources={"train": source}).convert()
    assert prepared.splits["train"][0]["all_answers"] == ["William Shakespeare", "Shakespeare"]
    assert len(prepared.splits["train"][0]["evidence"]) == 1


def test_hotpotqa_adapter_maps_supporting_titles_to_documents(tmp_path) -> None:
    source = tmp_path / "hotpot.jsonl"
    write_jsonl(
        source,
        [
            {
                "_id": "h1",
                "question": "Who wrote Hamlet and where was he born?",
                "answer": "William Shakespeare",
                "context": [
                    ["Hamlet", ["Hamlet was written by William Shakespeare."]],
                    ["William Shakespeare", ["William Shakespeare was born in Stratford-upon-Avon."]],
                    ["Distractor", ["Unrelated text."]],
                ],
                "supporting_facts": [["Hamlet", 0], ["William Shakespeare", 0]],
                "type": "bridge",
            }
        ],
    )
    prepared = HotpotQAAdapter(sources={"train": source}).convert()
    sample = prepared.splits["train"][0]
    assert len(sample["evidence"]) == 2
    assert sample["metadata"]["supporting_titles"] == ["Hamlet", "William Shakespeare"]


def test_adapter_prepare_writes_uniform_bundle_and_report(tmp_path) -> None:
    source = tmp_path / "nq.jsonl"
    rows = [
        {
            "id": f"nq{index}",
            "question": f"Question {index}?",
            "answers": [f"Answer {index}"],
            "positive_ctxs": [{"passage_id": f"doc-{index}", "text": f"Evidence with Answer {index}."}],
        }
        for index in range(10)
    ]
    write_jsonl(source, rows)
    output = tmp_path / "prepared"
    report = NaturalQuestionsAdapter(sources={"train": source}, seed=7).prepare(output)
    assert report["validation"]["ok"] is True
    assert report["rows"] == {"train": 8, "dev": 1, "test": 1}
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "corpus.jsonl", "adapter_report.json"):
        assert (output / name).exists()
