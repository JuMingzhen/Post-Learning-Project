from __future__ import annotations

import unittest

from math_reasoning_posttrain.formatting import build_sft_sample, build_user_prompt, format_completion


class FormattingTests(unittest.TestCase):
    def test_user_prompt_contains_problem(self) -> None:
        prompt = build_user_prompt("What is 2 + 2?")
        self.assertIn("Solve the following math problem step by step.", prompt)
        self.assertIn("What is 2 + 2?", prompt)

    def test_completion_uses_required_layout(self) -> None:
        completion = format_completion("Add the two numbers.", "4")
        self.assertIn("Reasoning:", completion)
        self.assertIn("Final Answer: \\boxed{4}", completion)

    def test_sft_sample_contains_prompt_completion_and_messages(self) -> None:
        sample = build_sft_sample("What is 2 + 2?", "Add the numbers.", "4", "toy")
        self.assertEqual(sample["ground_truth"], "4")
        self.assertEqual(sample["source"], "toy")
        self.assertEqual(sample["messages"][0]["role"], "user")
        self.assertEqual(sample["messages"][1]["role"], "assistant")
        self.assertIn("Final Answer: \\boxed{4}", sample["completion"])


if __name__ == "__main__":
    unittest.main()

