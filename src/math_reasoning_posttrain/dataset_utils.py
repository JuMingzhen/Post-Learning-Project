from __future__ import annotations

import hashlib
from typing import Any, Iterable

from math_reasoning_posttrain.formatting import build_sft_sample, build_user_prompt
from math_reasoning_posttrain.math_utils import looks_english, normalize_answer
from math_reasoning_posttrain.schemas import RLSample, SFTSample


def pick_first(record: dict[str, Any], keys: Iterable[str], default: str = "") -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return default


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_dirty_text(text: str, min_chars: int = 10, max_chars: int = 8000) -> bool:
    candidate = (text or "").strip()
    if len(candidate) < min_chars or len(candidate) > max_chars:
        return True
    weird_ratio = sum(1 for char in candidate if ord(char) < 32 and char not in "\n\t\r")
    return weird_ratio > 0


def record_to_sft_sample(record: dict[str, Any], source: str) -> SFTSample | None:
    problem = str(pick_first(record, ["problem", "question", "prompt"], default="")).strip()
    reasoning = str(pick_first(record, ["solution", "response", "cot", "completion"], default="")).strip()
    answer = str(pick_first(record, ["answer", "final_answer", "solution"], default="")).strip()

    if not problem or not reasoning or not answer:
        return None
    if is_dirty_text(problem, max_chars=3000) or is_dirty_text(reasoning, max_chars=12000):
        return None
    if not looks_english(problem):
        return None

    normalized_answer = normalize_answer(answer)
    if not normalized_answer:
        return None
    return build_sft_sample(
        problem=problem,
        reasoning=reasoning,
        final_answer=normalized_answer,
        source=source,
    )


def record_to_rl_sample(record: dict[str, Any], source: str, difficulty: str | None) -> RLSample | None:
    problem = str(pick_first(record, ["prompt", "problem", "question"], default="")).strip()
    answer = str(pick_first(record, ["solution", "answer", "final_answer"], default="")).strip()
    raw_source = str(pick_first(record, ["source", "data_source"], default=source)).strip() or source

    if not problem or not answer:
        return None
    if is_dirty_text(problem, max_chars=3000) or is_dirty_text(answer, min_chars=1, max_chars=256):
        return None
    if not looks_english(problem):
        return None

    normalized_answer = normalize_answer(answer)
    if not normalized_answer:
        return None
    return {
        "prompt": build_user_prompt(problem),
        "ground_truth": normalized_answer,
        "source": raw_source,
        "difficulty": difficulty,
    }
