from __future__ import annotations

from typing import Literal, NotRequired, TypedDict


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class SFTSample(TypedDict):
    messages: list[ChatMessage]
    prompt: NotRequired[str]
    completion: NotRequired[str]
    text: NotRequired[str]
    ground_truth: str
    source: str


class RLSample(TypedDict):
    prompt: str
    ground_truth: str
    source: str
    difficulty: str | None


class EvalResult(TypedDict):
    dataset: str
    model_name: str
    accuracy: float
    format_rate: float
    avg_tokens: float

