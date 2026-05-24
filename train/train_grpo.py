from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from math_reasoning_posttrain.config import load_yaml_config
from math_reasoning_posttrain.io_utils import write_json
from math_reasoning_posttrain.logging_utils import apply_wandb_env
from math_reasoning_posttrain.modeling import load_tokenizer
from math_reasoning_posttrain.rewards import (
    correctness_reward,
    format_reward,
    length_termination_reward,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GRPO for the math reasoning project.")
    parser.add_argument("--config", required=True)
    return parser


def build_peft_config(config: dict) -> LoraConfig | None:
    peft_config = config.get("peft", {})
    if not peft_config.get("enabled", True):
        return None
    return LoraConfig(
        r=peft_config.get("r", 32),
        lora_alpha=peft_config.get("lora_alpha", 64),
        lora_dropout=peft_config.get("lora_dropout", 0.05),
        bias=peft_config.get("bias", "none"),
        task_type=peft_config.get("task_type", "CAUSAL_LM"),
        target_modules=peft_config.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        ),
    )


def main() -> None:
    args = build_argument_parser().parse_args()
    config = load_yaml_config(args.config)

    data_config = config["data"]
    model_config = config["model"]
    train_config = config["training"]
    apply_wandb_env(train_config)

    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "json",
        data_files={
            "train": data_config["train_file"],
            "eval": data_config["eval_file"],
        },
    )

    tokenizer = load_tokenizer(model_config["model_name_or_path"])
    grpo_args = GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=train_config.get("learning_rate", 1e-6),
        num_train_epochs=train_config.get("num_train_epochs", 1),
        per_device_train_batch_size=train_config.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=train_config.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=train_config.get("gradient_accumulation_steps", 8),
        num_generations=train_config.get("num_generations", 4),
        max_prompt_length=train_config.get("max_prompt_length", 1024),
        max_completion_length=train_config.get("max_completion_length", 512),
        logging_steps=train_config.get("logging_steps", 5),
        eval_strategy=train_config.get("eval_strategy", "steps"),
        eval_steps=train_config.get("eval_steps", 50),
        save_strategy=train_config.get("save_strategy", "steps"),
        save_steps=train_config.get("save_steps", 50),
        save_total_limit=train_config.get("save_total_limit", 3),
        bf16=train_config.get("bf16", True),
        fp16=train_config.get("fp16", False),
        gradient_checkpointing=train_config.get("gradient_checkpointing", True),
        save_safetensors=train_config.get("save_safetensors", True),
        report_to=train_config.get("report_to", "none"),
        run_name=train_config.get("wandb_run_name"),
        log_completions=train_config.get("log_completions", True),
        use_vllm=train_config.get("use_vllm", False),
        vllm_mode=train_config.get("vllm_mode", "server"),
        vllm_gpu_memory_utilization=train_config.get("vllm_gpu_memory_utilization", 0.7),
        deepspeed=train_config.get("deepspeed"),
        temperature=train_config.get("temperature", 1.0),
        top_p=train_config.get("top_p", 1.0),
    )

    trainer = GRPOTrainer(
        model=model_config["model_name_or_path"],
        reward_funcs=[correctness_reward, format_reward, length_termination_reward],
        args=grpo_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        processing_class=tokenizer,
        peft_config=build_peft_config(config),
    )

    train_result = trainer.train(resume_from_checkpoint=train_config.get("resume_from_checkpoint"))
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    metrics = dict(train_result.metrics)
    metrics["train_samples"] = len(dataset["train"])
    metrics["eval_samples"] = len(dataset["eval"])
    write_json(output_dir / "train_metrics.json", metrics)


if __name__ == "__main__":
    main()
