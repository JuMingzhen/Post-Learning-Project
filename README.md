# Math Reasoning Post-Training Project

This repository is an end-to-end post-training project for a math reasoning LLM:

- base model: `Qwen/Qwen3-8B-Base`
- SFT cold start: `AI-MO/NuminaMath-CoT`
- RL verification stage: `open-r1/DAPO-Math-17k-Processed`
- RL main stage: `open-r1/Big-Math-RL-Verified-Processed`
- training objective: produce step-by-step reasoning plus a verifiable final answer

The project is intentionally structured like a small, reproducible Open-R1 / DeepSeek-R1 style pipeline, but with engineering choices that are easier to understand and modify.

## What You Get

- data preparation scripts for SFT, RL, and holdout construction
- shared utilities for prompt formatting, answer extraction, normalization, and reward functions
- TRL-based SFT and GRPO training entrypoints
- offline evaluation and case-study generation
- a small demo app for comparing base / SFT / RL checkpoints
- tests for the core formatting, normalization, reward, and data conversion logic

## Repository Layout

```text
configs/   Example configs for SFT, GRPO, evaluation, and DeepSpeed
data/      Dataset download, filtering, sampling, and JSONL export scripts
demo/      Lightweight local comparison app
eval/      Offline evaluation and case-study tooling
reports/   Experiment report template
src/       Shared Python package used by every script
tests/     Small unit tests for critical logic
train/     SFT and GRPO training entrypoints
```

## Quick Start

### 1. Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .[full]
```


If you do not need plotting, vLLM, or Gradio, a smaller install is enough:

```bash
pip install -e .
```

If you want experiment logs in Weights & Biases, install the client too:

```bash
pip install wandb
wandb login
```

### 2. Prepare SFT Data

```bash
python data/prepare_sft.py \
  --output-dir outputs/data/sft_numina \
  --max-train-samples 100000 \
  --eval-samples 2000
```

### 3. Prepare RL Data

Smoke-test stage:

```bash
python data/prepare_rl.py \
  --dataset-kind dapo \
  --output-dir outputs/data/rl_dapo \
  --eval-samples 512
```

Main stage:

```bash
python data/prepare_rl.py \
  --dataset-kind big_math \
  --subset level_3_4_5 \
  --output-dir outputs/data/rl_bigmath \
  --eval-samples 1024
```

### 4. Train SFT

Single-process quick check:

```bash
python train/train_sft.py --config configs/sft_qwen3_8b_lora.yaml
```

Recommended multi-GPU run for `4 x A100 40GB`:

```bash
torchrun --nproc_per_node=4 train/train_sft.py --config configs/sft_qwen3_8b_lora_4xa10040g.yaml
```

If you prefer a small launch helper:

```bash
bash scripts/launch_sft_4xa100.sh
```

### 4.1 Weights & Biases Logging

This project uses two layers for W&B configuration:

1. Trainer-side fields passed into `SFTConfig` / `GRPOConfig`
   - `report_to`
   - `run_name`
2. W&B environment variables set by the training script before the trainer is built
   - `WANDB_PROJECT`
   - `WANDB_ENTITY`
   - `WANDB_RUN_GROUP`
   - `WANDB_MODE`

The mapping is:

```yaml
training:
  report_to: "wandb"
  wandb_run_name: "sft-qwen3-8b-numina"
  wandb_project: "qwen3-8B-post_training"
  wandb_entity: "your_team_or_username"   # optional
  wandb_group: "sft-baselines"            # optional
  wandb_mode: "online"                    # optional, can be "offline"
```


If you prefer shell-side control instead of YAML, that also works:

```bash
export WANDB_PROJECT=qwen3-8B-post_training
export WANDB_ENTITY=your_team_or_username
torchrun --nproc_per_node=4 train/train_sft.py --config configs/sft_qwen3_8b_lora_4xa10040g.yaml
```

### 5. Train GRPO

Smoke-test:

```bash
python train/train_grpo.py --config configs/grpo_dapo_smoke.yaml
```

Main run:

```bash
python train/train_grpo.py --config configs/grpo_bigmath_main.yaml
```

### 6. Evaluate

```bash
python eval/evaluate.py \
  --config configs/eval_qwen3_math.yaml \
  --model-path checkpoints/grpo-bigmath-final
```

### 7. Generate Case Studies

```bash
python eval/make_case_studies.py \
  --predictions outputs/eval/grpo_bigmath_eval_predictions.jsonl \
  --output reports/case_studies.md
```

## What Code Actually Runs in Multi-GPU SFT?

When you launch:

```bash
torchrun --nproc_per_node=4 train/train_sft.py --config configs/sft_qwen3_8b_lora_4xa10040g.yaml
```

the actual Python file being executed is:

- `train/train_sft.py`

`torchrun` does not run a hidden training script. It starts 4 Python worker processes, and each worker runs the same file:

- process 0 runs `train/train_sft.py`
- process 1 runs `train/train_sft.py`
- process 2 runs `train/train_sft.py`
- process 3 runs `train/train_sft.py`

Each process is attached to one GPU. The difference between them is not the file being executed. The difference is the distributed environment injected by `torchrun`, such as `RANK`, `LOCAL_RANK`, and `WORLD_SIZE`.

### Execution Flow

Inside `train/train_sft.py`, the code path is:

1. `main()` reads the YAML config from `--config`.
2. `load_dataset(...)` loads the prepared `train.jsonl` and `eval.jsonl`.
3. `load_tokenizer(...)` loads the tokenizer.
4. `AutoModelForCausalLM.from_pretrained(...)` loads the base model.
5. `build_peft_config(...)` creates the LoRA adapter config.
6. `SFTConfig(...)` builds the TRL / Hugging Face training arguments.
7. `SFTTrainer(...)` wraps the model, tokenizer, datasets, and LoRA config together.
8. `trainer.train(...)` starts the real training loop.

So the single most important line is:

```python
trainer.train(...)
```

That is the point where the actual training loop begins.

### Who Handles the Multi-GPU Logic?

This repository does not manually implement `DistributedDataParallel` in Python code. Instead, multi-GPU behavior is handled by the stack below:

1. `torchrun`
   It launches one worker process per GPU and sets up the distributed environment.
2. `TRL SFTTrainer` / Hugging Face `Trainer`
   It detects the distributed environment and switches into distributed training mode automatically.
3. `DeepSpeed`
   It is enabled by the config field:

   ```yaml
   deepspeed: configs/deepspeed_zero3.json
   ```

   This lets DeepSpeed manage memory optimization and parameter / optimizer state sharding.

In other words, the Python file stays relatively clean, while the heavy distributed work is delegated to PyTorch distributed + Trainer + DeepSpeed.

### What Happens During One Training Step?

For the recommended `4 x A100 40GB` setup in `configs/sft_qwen3_8b_lora_4xa10040g.yaml`:

- `per_device_train_batch_size = 4`
- `gradient_accumulation_steps = 8`
- `world_size = 4`

So the effective global batch size is:

```text
4 GPUs x 4 samples/GPU x 8 accumulation steps = 128 samples
```

At runtime:

1. each GPU processes its local mini-batch
2. gradients are synchronized across GPUs
3. this repeats for `8` accumulation steps
4. the optimizer updates once after the accumulated gradients are ready

So if you ask "what code is really running?", the shortest correct answer is:

> `torchrun` starts 4 copies of `train/train_sft.py`, and the actual training loop is executed by `trainer.train(...)` inside that file.

### Relevant Files

- `train/train_sft.py`: the SFT training entrypoint
- `configs/sft_qwen3_8b_lora_4xa10040g.yaml`: recommended 4xA100 SFT config
- `configs/deepspeed_zero3.json`: DeepSpeed ZeRO-3 setup
- `docs/sft_multigpu_4xa10040g_guide.md`: a longer step-by-step explanation

## Data Format

### SFT Sample

```json
{
  "messages": [
    {"role": "user", "content": "Solve the following math problem step by step.\n\nProblem:\n..."},
    {"role": "assistant", "content": "Reasoning: ...\nFinal Answer: \\boxed{...}"}
  ],
  "prompt": "Solve the following math problem step by step.\n\nProblem:\n...",
  "completion": "Reasoning: ...\nFinal Answer: \\boxed{...}",
  "ground_truth": "...",
  "source": "numinamath_cot"
}
```

### RL Sample

```json
{
  "prompt": "Solve the following math problem step by step.\n\nProblem:\n...",
  "ground_truth": "...",
  "source": "big_math_rl",
  "difficulty": "level_3_4_5"
}
```

## Reward Design

The GRPO stage uses three simple reward functions:

1. `correctness_reward`: checks whether the extracted boxed answer matches the ground truth.
2. `format_reward`: checks whether the completion contains a valid `Final Answer: \boxed{...}` block.
3. `length_termination_reward`: discourages completions that are too short, too long, or obviously unfinished.

The point of this setup is to keep the RL pipeline interpretable. You should be able to explain every reward term in an interview without hand-waving.

## Project Milestones

1. Run a tiny SFT overfit experiment and confirm the format is learned.
2. Run GRPO on DAPO first and make sure reward curves are non-degenerate.
3. Scale to Big-Math and compare base vs SFT vs GRPO on a common evaluation set.
4. Write up the result using the template in `reports/experiment_report_template.md`.

## Notes

- This repository assumes English-first math reasoning.
- The default path is LoRA + BF16, not full fine-tuning.
- PPO, RM, and DPO are intentionally left out of `v1` so the project stays focused.
- If you later want a research extension, the cleanest next step is to add PPO baselines or compare different reward mixes.
