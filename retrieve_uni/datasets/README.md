# Dataset adapters

All adapters emit the same files:

```text
<output>/train.jsonl
<output>/dev.jsonl
<output>/test.jsonl
<output>/corpus.jsonl
<output>/adapter_report.json
```

Run an adapter with one or more `split=path` inputs:

```bash
bash retrieve_uni/scripts/prepare_dataset.sh \
  --dataset hotpotqa \
  --input train=/path/hotpot_train.json \
  --input dev=/path/hotpot_dev.json \
  --output-root data/retrieve_uni/hotpotqa
```

Supported names:

- `webqa`: Anil99 raw `question/evidences` rows or canonical rows; `--source-prefix Q_TRN` by default.
- `freshqa_zh`: canonical FreshQA-ZH rows or multilingual rows with embedded source documents.
- `nq` / `natural_questions`: official NQ documents, DPR `positive_ctxs`, or context-bearing NQ-Open rows.
- `triviaqa`: official/HF answer aliases plus entity pages, search results, or context rows.
- `hotpotqa`: official list context or HF columnar context/supporting-facts structures.

Adapters never create evidence documents from the gold answer. Samples without grounded evidence are skipped and reported.
If only a train input is supplied and it contains at least three rows, a deterministic 80/10/10 split is generated.
For the paper protocol, add `--paper-protocol`: WebQA then deduplicates `(query, gold_answer)` and
stratifies by evidence count using the five appendix seeds; FreshQA-ZH keeps connected source/evidence
groups together and uses 70/15/15. The adapter report records the exact split protocol and seeds.

Optional Hugging Face download example:

```bash
bash retrieve_uni/scripts/download_hf.sh \
  --adapter hotpotqa \
  --output-root data/raw/hotpotqa
```

Pin `--revision` to a commit SHA for a formal reproduction run.
