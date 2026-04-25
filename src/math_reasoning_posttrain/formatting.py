from __future__ import annotations

from typing import Iterable

from math_reasoning_posttrain.schemas import ChatMessage, SFTSample

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful mathematical reasoning assistant. "
    "Solve the problem step by step. "
    "Always end with a line formatted exactly as: Final Answer: \\boxed{your_answer}"
)


def build_user_prompt(problem: str) -> str:
    problem = (problem or "").strip()
    return f"Solve the following math problem step by step.\n\nProblem:\n{problem}"


def format_completion(reasoning: str, final_answer: str) -> str:
    cleaned_reasoning = (reasoning or "").strip()
    cleaned_final_answer = (final_answer or "").strip()
    return f"Reasoning: {cleaned_reasoning}\nFinal Answer: \\boxed{{{cleaned_final_answer}}}"


def build_sft_messages(problem: str, reasoning: str, final_answer: str) -> list[ChatMessage]:
    return [
        {"role": "user", "content": build_user_prompt(problem)},
        {"role": "assistant", "content": format_completion(reasoning, final_answer)},
    ]


def render_messages_as_text(messages: Iterable[ChatMessage], system_prompt: str | None = None) -> str:
    chunks: list[str] = []
    if system_prompt:
        chunks.append(f"System: {system_prompt}")
    for message in messages:
        role = message["role"].capitalize()
        chunks.append(f"{role}: {message['content'].strip()}")
    return "\n\n".join(chunks).strip()


def build_sft_sample(problem: str, reasoning: str, final_answer: str, source: str) -> SFTSample:
    prompt = build_user_prompt(problem)
    completion = format_completion(reasoning, final_answer)
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion},
    ]
    text = render_messages_as_text(messages, system_prompt=DEFAULT_SYSTEM_PROMPT)
    return {
        "messages": messages,
        "prompt": prompt,
        "completion": completion,
        "text": text,
        "ground_truth": final_answer.strip(),
        "source": source,
    }

