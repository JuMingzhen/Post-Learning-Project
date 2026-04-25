from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

try:
    import sympy
except Exception:  # pragma: no cover - sympy is optional at runtime
    sympy = None


BOXED_PATTERN = re.compile(r"\\boxed\s*\{")
FINAL_ANSWER_PATTERN = re.compile(
    r"Final\s+Answer\s*:\s*(.+)$",
    flags=re.IGNORECASE | re.MULTILINE,
)
CHINESE_CHAR_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def extract_braced_text(text: str, start_index: int) -> str:
    depth = 0
    buffer: list[str] = []
    for character in text[start_index:]:
        if character == "{":
            depth += 1
            if depth > 1:
                buffer.append(character)
        elif character == "}":
            depth -= 1
            if depth == 0:
                return "".join(buffer)
            buffer.append(character)
        else:
            buffer.append(character)
    return "".join(buffer).strip()


def extract_boxed_answer(text: str) -> str:
    if not text:
        return ""
    match = BOXED_PATTERN.search(text)
    if not match:
        return ""
    return extract_braced_text(text, match.end() - 1).strip()


def extract_final_answer_line(text: str) -> str:
    if not text:
        return ""
    match = FINAL_ANSWER_PATTERN.search(text)
    if not match:
        return ""
    line = match.group(1).strip()
    boxed = extract_boxed_answer(line)
    return boxed or line


def strip_latex_wrappers(text: str) -> str:
    result = text.strip()
    wrappers = [
        ("\\(", "\\)"),
        ("\\[", "\\]"),
        ("$", "$"),
    ]
    changed = True
    while changed:
        changed = False
        for left, right in wrappers:
            if result.startswith(left) and result.endswith(right) and len(result) >= len(left) + len(right):
                result = result[len(left) : len(result) - len(right)].strip()
                changed = True
    return result


def convert_simple_latex_to_plain(text: str) -> str:
    result = strip_latex_wrappers(text)
    result = result.replace("\\left", "").replace("\\right", "")
    result = result.replace("\\!", "").replace("\\,", "")
    result = result.replace("\\%", "%")

    frac_pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    sqrt_pattern = re.compile(r"\\sqrt\{([^{}]+)\}")

    previous = None
    while previous != result:
        previous = result
        result = frac_pattern.sub(r"(\1)/(\2)", result)
        result = sqrt_pattern.sub(r"sqrt(\1)", result)

    result = result.replace("^", "**")
    result = result.strip().rstrip(".")
    return re.sub(r"\s+", " ", result)


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    result = str(text).strip()
    if not result:
        return ""
    result = extract_boxed_answer(result) or extract_final_answer_line(result) or result
    result = convert_simple_latex_to_plain(result)
    result = result.replace(" ", "")
    result = result.replace("{", "(").replace("}", ")")
    result = result.replace("[", "(").replace("]", ")")
    return result.lower()


def parse_decimal(text: str) -> Decimal | None:
    candidate = normalize_answer(text)
    if not candidate:
        return None
    candidate = candidate.replace("(", "").replace(")", "")
    if candidate.endswith("%"):
        try:
            return Decimal(candidate[:-1]) / Decimal("100")
        except InvalidOperation:
            return None
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


def parse_fraction(text: str) -> Fraction | None:
    candidate = normalize_answer(text)
    if not candidate:
        return None
    candidate = candidate.replace("(", "").replace(")", "")
    try:
        return Fraction(candidate)
    except (ValueError, ZeroDivisionError):
        return None


def are_equivalent_answers(predicted: str, reference: str, tolerance: float = 1e-6) -> bool:
    pred_norm = normalize_answer(predicted)
    ref_norm = normalize_answer(reference)
    if not pred_norm or not ref_norm:
        return False
    if pred_norm == ref_norm:
        return True

    pred_fraction = parse_fraction(pred_norm)
    ref_fraction = parse_fraction(ref_norm)
    if pred_fraction is not None and ref_fraction is not None:
        return pred_fraction == ref_fraction

    pred_decimal = parse_decimal(pred_norm)
    ref_decimal = parse_decimal(ref_norm)
    if pred_decimal is not None and ref_decimal is not None:
        return abs(float(pred_decimal - ref_decimal)) <= tolerance

    if sympy is not None:
        try:
            pred_expr = sympy.simplify(pred_norm)
            ref_expr = sympy.simplify(ref_norm)
            difference = sympy.simplify(pred_expr - ref_expr)
            if difference == 0:
                return True
            if difference.is_number:
                return math.isclose(float(difference), 0.0, abs_tol=tolerance)
        except Exception:
            pass

    return False


def looks_english(text: str, min_ascii_ratio: float = 0.85) -> bool:
    if not text or CHINESE_CHAR_PATTERN.search(text):
        return False
    ascii_characters = sum(1 for character in text if ord(character) < 128)
    return ascii_characters / max(len(text), 1) >= min_ascii_ratio
