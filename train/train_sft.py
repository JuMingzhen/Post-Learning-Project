from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from math_reasoning_posttrain.config import load_yaml_config
from math_reasoning_posttrain.io_utils import write_json
from math_reasoning_posttrain.logging_utils import apply_wandb_env
from math_reasoning_posttrain.modeling import infer_torch_dtype, load_tokenizer


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SFT for the math reasoning project.")
    parser.add_argument("--config", required=True)
    return parser


def build_peft_config(config: dict) -> LoraConfig | None:
    peft_config = config.get("peft", {})
    if not peft_config.get("enabled", True):
        return None
    return LoraConfig(
        r=peft_config.get("r", 16),
        lora_alpha=peft_config.get("lora_alpha", 32),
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
    model = AutoModelForCausalLM.from_pretrained(
        model_config["model_name_or_path"],
        trust_remote_code=True,
        torch_dtype=infer_torch_dtype(model_config.get("torch_dtype", "bf16")),
        attn_implementation=model_config.get("attn_implementation"),
    )
    if train_config.get("gradient_checkpointing", True):
        model.config.use_cache = False

    # Use TRL's SFTConfig instead of plain TrainingArguments.
    # SFTConfig inherits the normal Trainer arguments and also supports
    # SFT-specific fields such as max_length / packing / completion_only_loss.
    training_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_config.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=train_config.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=train_config.get("gradient_accumulation_steps", 8),
        learning_rate=train_config.get("learning_rate", 2e-5),
        lr_scheduler_type=train_config.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_config.get("warmup_ratio", 0.03),
        num_train_epochs=train_config.get("num_train_epochs", 1),
        logging_steps=train_config.get("logging_steps", 10),
        eval_strategy=train_config.get("eval_strategy", "steps"),
        eval_steps=train_config.get("eval_steps", 100),
        save_strategy=train_config.get("save_strategy", "steps"),
        save_steps=train_config.get("save_steps", 100),
        save_total_limit=train_config.get("save_total_limit", 3),
        bf16=train_config.get("bf16", True),
        fp16=train_config.get("fp16", False),
        seed=train_config.get("seed", 42),
        weight_decay=train_config.get("weight_decay", 0.0),
        max_grad_norm=train_config.get("max_grad_norm", 1.0),
        gradient_checkpointing=train_config.get("gradient_checkpointing", True),
        max_length=train_config.get("max_length", 2048),
        packing=train_config.get("packing", False),
        completion_only_loss=train_config.get("completion_only_loss", True),
        dataset_num_proc=train_config.get("dataset_num_proc"),
        dataloader_num_workers=train_config.get("dataloader_num_workers", 4),
        ddp_find_unused_parameters=train_config.get("ddp_find_unused_parameters", False),
        save_safetensors=train_config.get("save_safetensors", True),
        report_to=train_config.get("report_to", "none"),
        run_name=train_config.get("wandb_run_name"),
        deepspeed=train_config.get("deepspeed"),
        logging_first_step=True,
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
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
