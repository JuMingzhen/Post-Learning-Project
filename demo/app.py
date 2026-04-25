from __future__ import annotations

import argparse

from math_reasoning_posttrain.modeling import load_causal_lm, load_tokenizer


def run_generation(model_path: str, prompt: str, max_new_tokens: int) -> str:
    tokenizer = load_tokenizer(model_path)
    model = load_causal_lm(model_path, dtype="bf16", device_map="auto")
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    generated = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = generated[0][encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Small comparison demo for base / SFT / RL checkpoints.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--sft-model", required=True)
    parser.add_argument("--rl-model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    print("=" * 80)
    print("BASE MODEL")
    print("=" * 80)
    print(run_generation(args.base_model, args.prompt, args.max_new_tokens))
    print()
    print("=" * 80)
    print("SFT MODEL")
    print("=" * 80)
    print(run_generation(args.sft_model, args.prompt, args.max_new_tokens))
    print()
    print("=" * 80)
    print("RL MODEL")
    print("=" * 80)
    print(run_generation(args.rl_model, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()

