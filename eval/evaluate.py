from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from math_reasoning_posttrain.config import load_yaml_config
from math_reasoning_posttrain.io_utils import write_json, write_jsonl
from math_reasoning_posttrain.math_utils import are_equivalent_answers, extract_boxed_answer
from math_reasoning_posttrain.modeling import load_causal_lm, load_tokenizer
from math_reasoning_posttrain.schemas import EvalResult


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline evaluation for math reasoning checkpoints.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", required=True)
    return parser


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float) -> str:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-5),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[0][encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    args = build_argument_parser().parse_args()
    config = load_yaml_config(args.config)

    output_dir = Path(config["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "json",
        data_files={"eval": config["data"]["eval_file"]},
    )["eval"]

    tokenizer = load_tokenizer(args.model_path)
    model = load_causal_lm(
        args.model_path,
        dtype=config["model"].get("torch_dtype", "bf16"),
        device_map=config["model"].get("device_map", "auto"),
    )
    model.eval()

    predictions = []
    correct = 0
    format_ok = 0
    token_total = 0

    for row in tqdm(dataset, desc="Evaluating"):
        completion = generate_answer(
            model=model,
            tokenizer=tokenizer,
            prompt=row["prompt"],
            max_new_tokens=config["evaluation"].get("max_new_tokens", 512),
            temperature=config["evaluation"].get("temperature", 0.0),
        )
        predicted_answer = extract_boxed_answer(completion)
        is_correct = are_equivalent_answers(predicted_answer, row["ground_truth"])
        has_format = bool(predicted_answer) and "Final Answer:" in completion

        predictions.append(
            {
                "prompt": row["prompt"],
                "ground_truth": row["ground_truth"],
                "completion": completion,
                "predicted_answer": predicted_answer,
                "is_correct": is_correct,
                "has_required_format": has_format,
                "source": row.get("source"),
                "difficulty": row.get("difficulty"),
            }
        )
        correct += int(is_correct)
        format_ok += int(has_format)
        token_total += len(tokenizer.encode(completion, add_special_tokens=False))

    result: EvalResult = {
        "dataset": config["data"].get("dataset_name", "local_eval"),
        "model_name": args.model_path,
        "accuracy": correct / max(len(dataset), 1),
        "format_rate": format_ok / max(len(dataset), 1),
        "avg_tokens": token_total / max(len(dataset), 1),
    }

    safe_name = Path(args.model_path).name.replace("/", "_")
    write_json(output_dir / f"{safe_name}_summary.json", result)
    write_jsonl(output_dir / f"{safe_name}_predictions.jsonl", predictions)


if __name__ == "__main__":
    main()

