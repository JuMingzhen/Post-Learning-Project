from __future__ import annotations

import argparse
from pathlib import Path

from math_reasoning_posttrain.io_utils import read_json, ensure_parent


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot evaluation summary JSON files.")
    parser.add_argument("--summaries", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("matplotlib is required for plotting. Install with `pip install -e .[eval]`.") from exc

    rows = [read_json(path) for path in args.summaries]
    labels = [Path(row["model_name"]).name for row in rows]
    accuracies = [row["accuracy"] for row in rows]
    format_rates = [row["format_rate"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, accuracies)
    axes[0].set_title("Accuracy")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(labels, format_rates)
    axes[1].set_title("Format Rate")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    output_path = ensure_parent(args.output)
    fig.savefig(output_path, dpi=160)


if __name__ == "__main__":
    main()

