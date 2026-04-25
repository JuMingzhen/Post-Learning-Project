from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from math_reasoning_posttrain.dataset_utils import record_to_rl_sample
from math_reasoning_posttrain.io_utils import write_json, write_jsonl


DATASET_PRESETS = {
    "dapo": {
        "dataset_name": "open-r1/DAPO-Math-17k-Processed",
        "source_name": "dapo_math",
        "default_subset": "all",
        "default_split": "train",
    },
    "big_math": {
        "dataset_name": "open-r1/Big-Math-RL-Verified-Processed",
        "source_name": "big_math_rl",
        "default_subset": "level_3_4_5",
        "default_split": "train",
    },
}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare RL data for GRPO.")
    parser.add_argument("--dataset-kind", choices=sorted(DATASET_PRESETS), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-train-samples", type=int, default=100000)
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    preset = DATASET_PRESETS[args.dataset_kind]
    subset = args.subset or preset["default_subset"]
    split = args.split or preset["default_split"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(preset["dataset_name"], subset, split=split)
    dataset = dataset.shuffle(seed=args.seed)

    target_total = args.max_train_samples + args.eval_samples
    accepted_rows = []
    skipped_rows = 0

    for record in tqdm(dataset, desc=f"Preparing RL rows ({args.dataset_kind})"):
        sample = record_to_rl_sample(record, source=preset["source_name"], difficulty=subset)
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
            "dataset_kind": args.dataset_kind,
            "dataset_name": preset["dataset_name"],
            "subset": subset,
            "split": split,
            "requested_train_samples": args.max_train_samples,
            "requested_eval_samples": args.eval_samples,
            "written_train_samples": len(train_rows),
            "written_eval_samples": len(eval_rows),
            "skipped_rows": skipped_rows,
        },
    )


if __name__ == "__main__":
    main()

