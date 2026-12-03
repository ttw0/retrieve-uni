"""Optional Hugging Face dataset downloader for adapter inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .base import write_jsonl


DEFAULTS = {
    "freshqa_zh": ("SeaLLMs/FreshQA-multilingual", "default"),
    "nq": ("google-research-datasets/natural_questions", "default"),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor"),
}


def download_hf(
    *,
    dataset: str,
    output_root: str | Path,
    name: str = "",
    revision: str = "main",
    split_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Hugging Face download requires the datasets package") from exc
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    split_map = split_map or {"train": "train", "dev": "validation", "test": "test"}
    report = {"dataset": dataset, "name": name, "revision": revision, "splits": {}}
    for target_split, source_split in split_map.items():
        try:
            values = load_dataset(dataset, name or None, split=source_split, revision=revision)
        except ValueError:
            if target_split == "test":
                continue
            raise
        path = output / f"{target_split}.jsonl"
        write_jsonl(path, (dict(row) for row in values))
        report["splits"][target_split] = {"source_split": source_split, "path": str(path), "rows": len(values)}
    (output / "download_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_split(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("split mapping must use target=source")
    return tuple(value.split("=", 1))  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Hugging Face rows before dataset adaptation.")
    parser.add_argument("--adapter", choices=sorted(DEFAULTS), default="")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--name", default="")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--split", action="append", type=parse_split, default=[])
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    default_dataset, default_name = DEFAULTS.get(args.adapter, ("", ""))
    dataset = args.dataset or default_dataset
    if not dataset:
        raise ValueError("provide --dataset or --adapter with a registered HF default")
    report = download_hf(
        dataset=dataset,
        name=args.name or default_name,
        revision=args.revision,
        split_map=dict(args.split) or None,
        output_root=args.output_root,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
