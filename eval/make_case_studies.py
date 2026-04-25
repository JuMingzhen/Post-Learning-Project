from __future__ import annotations

import argparse
from pathlib import Path

from math_reasoning_posttrain.io_utils import read_jsonl, ensure_parent


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a markdown case-study file from prediction logs.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-cases", type=int, default=5)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    rows = list(read_jsonl(args.predictions))
    correct_rows = [row for row in rows if row.get("is_correct")]
    incorrect_rows = [row for row in rows if not row.get("is_correct")]

    selected = correct_rows[: max(args.max_cases // 2, 1)] + incorrect_rows[: args.max_cases]
    selected = selected[: args.max_cases]

    output_path = ensure_parent(args.output)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("# Case Studies\n\n")
        for index, row in enumerate(selected, start=1):
            handle.write(f"## Case {index}\n\n")
            handle.write(f"- Correct: `{row.get('is_correct')}`\n")
            handle.write(f"- Ground truth: `{row.get('ground_truth', '')}`\n")
            handle.write(f"- Predicted answer: `{row.get('predicted_answer', '')}`\n")
            handle.write(f"- Source: `{row.get('source', '')}`\n\n")
            handle.write("### Prompt\n\n")
            handle.write("```text\n")
            handle.write((row.get("prompt") or "").strip() + "\n")
            handle.write("```\n\n")
            handle.write("### Completion\n\n")
            handle.write("```text\n")
            handle.write((row.get("completion") or "").strip() + "\n")
            handle.write("```\n\n")


if __name__ == "__main__":
    main()

