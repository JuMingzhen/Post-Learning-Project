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

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .[full]
```

If you do not need plotting, vLLM, or Gradio, a smaller install is enough:

```bash
pip install -e .
```

### 2. Prepare SFT data

```bash
python data/prepare_sft.py \
  --output-dir outputs/data/sft_numina \
  --max-train-samples 100000 \
  --eval-samples 2000
```

### 3. Prepare RL data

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

```bash
python train/train_sft.py --config configs/sft_qwen3_8b_lora.yaml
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

### 7. Generate case studies

```bash
python eval/make_case_studies.py \
  --predictions outputs/eval/grpo_bigmath_eval_predictions.jsonl \
  --output reports/case_studies.md
```

## Data Format

### SFT sample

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

### RL sample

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

