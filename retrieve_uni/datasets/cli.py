"""Unified CLI for preparing all Retrieve-Uni benchmark datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ADAPTERS


def parse_source(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--input must use split=path")
    split, path = value.split("=", 1)
    if not path:
        raise argparse.ArgumentTypeError("--input path must not be empty")
    return split, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize QA datasets for Retrieve-Uni.")
    parser.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    parser.add_argument("--input", action="append", type=parse_source, required=True, help="split=path; repeat per split")
    parser.add_argument("--corpus", default="", help="optional canonical corpus JSONL")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--source-prefix", default="Q_TRN", help="WebQA only; empty accepts every id")
    parser.add_argument("--paper-protocol", action="store_true", help="apply appendix split/grouping rules where supported")
    args = parser.parse_args()
    sources = dict(args.input)
    adapter_cls = ADAPTERS[args.dataset]
    kwargs = {"sources": sources, "corpus_path": args.corpus, "seed": args.seed}
    if args.dataset == "webqa":
        kwargs["source_prefix"] = args.source_prefix
        kwargs["paper_protocol"] = args.paper_protocol
    elif args.dataset == "freshqa_zh":
        kwargs["paper_protocol"] = args.paper_protocol
    adapter = adapter_cls(**kwargs)
    report = adapter.prepare(args.output_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
