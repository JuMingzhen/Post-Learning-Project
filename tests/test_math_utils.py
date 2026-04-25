from __future__ import annotations

import unittest

from math_reasoning_posttrain.math_utils import (
    are_equivalent_answers,
    extract_boxed_answer,
    extract_final_answer_line,
    normalize_answer,
)


class MathUtilsTests(unittest.TestCase):
    def test_extract_boxed_answer(self) -> None:
        self.assertEqual(extract_boxed_answer(r"Final Answer: \boxed{\frac{1}{2}}"), r"\frac{1}{2}")

    def test_extract_final_answer_line(self) -> None:
        self.assertEqual(extract_final_answer_line("Reasoning: ...\nFinal Answer: 42"), "42")

    def test_normalize_answer(self) -> None:
        self.assertEqual(normalize_answer(r" \boxed{\frac{1}{2}} "), "(1)/(2)")

    def test_equivalent_answers_fraction_decimal(self) -> None:
        self.assertTrue(are_equivalent_answers(r"\boxed{\frac{1}{2}}", "0.5"))

    def test_equivalent_answers_exact_string(self) -> None:
        self.assertTrue(are_equivalent_answers("x+1", "x+1"))


if __name__ == "__main__":
    unittest.main()
