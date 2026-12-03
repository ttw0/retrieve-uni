#!/usr/bin/env python3
"""Evaluate materialized Retrieve-Uni trajectories without touching test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrieve_uni.evaluation import evaluate_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = evaluate_rows(rows)
    payload = {"input": args.input, "rows": len(rows), "metrics": metrics}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
