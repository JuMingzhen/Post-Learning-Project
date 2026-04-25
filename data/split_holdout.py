from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_reasoning_posttrain.dataset_utils import hash_text
from math_reasoning_posttrain.io_utils import read_jsonl, write_json


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a deterministic holdout split from JSONL files.")
    parser.add_argument("--inputs", nargs="+", required=True, help="One or more JSONL files.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-percent", type=float, default=5.0)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    holdout_threshold = int(args.holdout_percent * 100)
    train_handle = (output_dir / "train.jsonl").open("w", encoding="utf-8")
    holdout_handle = (output_dir / "holdout.jsonl").open("w", encoding="utf-8")
    train_count = 0
    holdout_count = 0

    try:
        for input_path in args.inputs:
            for row in read_jsonl(input_path):
                prompt = row.get("prompt") or row.get("messages", [{}])[0].get("content", "")
                bucket = int(hash_text(prompt)[:8], 16) % 10000
                destination = holdout_handle if bucket < holdout_threshold else train_handle
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                if destination is holdout_handle:
                    holdout_count += 1
                else:
                    train_count += 1
    finally:
        train_handle.close()
        holdout_handle.close()

    write_json(
        output_dir / "manifest.json",
        {
            "inputs": args.inputs,
            "holdout_percent": args.holdout_percent,
            "train_count": train_count,
            "holdout_count": holdout_count,
        },
    )


if __name__ == "__main__":
    main()
