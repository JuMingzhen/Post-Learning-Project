from __future__ import annotations

from typing import Any

from math_reasoning_posttrain.math_utils import are_equivalent_answers, extract_boxed_answer


def correctness_reward(completions: list[str], ground_truth: list[str], **_: Any) -> list[float]:
    rewards: list[float] = []
    for completion, target in zip(completions, ground_truth):
        predicted = extract_boxed_answer(completion) or completion
        rewards.append(1.0 if are_equivalent_answers(predicted, target) else 0.0)
    return rewards


def format_reward(completions: list[str], **_: Any) -> list[float]:
    rewards: list[float] = []
    for completion in completions:
        has_reasoning = "Reasoning:" in completion
        has_final = "Final Answer:" in completion
        has_boxed = bool(extract_boxed_answer(completion))
        rewards.append(0.25 if has_reasoning and has_final and has_boxed else 0.0)
    return rewards


def length_termination_reward(
    completions: list[str],
    min_words: int = 20,
    max_words: int = 400,
    **_: Any,
) -> list[float]:
    rewards: list[float] = []
    for completion in completions:
        word_count = len(completion.split())
        finished = completion.strip().endswith(("}", ".", ")", "]"))
        if word_count < min_words:
            rewards.append(-0.2)
        elif word_count > max_words:
            rewards.append(-0.2)
        elif not finished:
            rewards.append(-0.05)
        else:
            rewards.append(0.1)
    return rewards


def reward_breakdown(completions: list[str], ground_truth: list[str]) -> dict[str, list[float]]:
    return {
        "correctness": correctness_reward(completions=completions, ground_truth=ground_truth),
        "format": format_reward(completions=completions),
        "length": length_termination_reward(completions=completions),
    }


def aggregate_reward(completions: list[str], ground_truth: list[str]) -> list[float]:
    breakdown = reward_breakdown(completions=completions, ground_truth=ground_truth)
    totals: list[float] = []
    for index in range(len(completions)):
        totals.append(
            breakdown["correctness"][index]
            + breakdown["format"][index]
            + breakdown["length"][index]
        )
    return totals

