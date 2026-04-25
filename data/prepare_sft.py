from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from math_reasoning_posttrain.dataset_utils import record_to_sft_sample
from math_reasoning_posttrain.io_utils import write_json, write_jsonl


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare NuminaMath-CoT style data for SFT.")
    parser.add_argument("--dataset-name", default="AI-MO/NuminaMath-CoT")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-train-samples", type=int, default=100000)
    parser.add_argument("--eval-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-name", default="numinamath_cot")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    dataset = dataset.shuffle(seed=args.seed)

    target_total = args.max_train_samples + args.eval_samples
    accepted_rows = []
    skipped_rows = 0

    for record in tqdm(dataset, desc="Preparing SFT rows"):
        sample = record_to_sft_sample(record, source=args.source_name)
        if sample is None:
            skipped_rows += 1
            continue
        accepted_rows.append(sample)
        if len(accepted_rows) >= target_total:
            break

    eval_rows = accepted_rows[: args.eval_samples]
    train_rows = accepted_rows[args.eval_samples : args.eval_samples + args.max_train_samples]

    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "eval.jsonl", eval_rows)
    write_json(
        output_dir / "manifest.json",
        {
            "dataset_name": args.dataset_name,
            "dataset_split": args.dataset_split,
            "source_name": args.source_name,
            "requested_train_samples": args.max_train_samples,
            "requested_eval_samples": args.eval_samples,
            "written_train_samples": len(train_rows),
            "written_eval_samples": len(eval_rows),
            "skipped_rows": skipped_rows,
        },
    )


if __name__ == "__main__":
    main()

