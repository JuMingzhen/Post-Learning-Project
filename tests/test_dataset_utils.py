from __future__ import annotations

import unittest

from math_reasoning_posttrain.dataset_utils import record_to_rl_sample, record_to_sft_sample


class DatasetUtilsTests(unittest.TestCase):
    def test_record_to_sft_sample(self) -> None:
        record = {
            "problem": "If x + 1 = 3, what is x?",
            "solution": "Subtract 1 from both sides.",
            "answer": "2",
        }
        sample = record_to_sft_sample(record, source="toy")
        self.assertIsNotNone(sample)
        self.assertEqual(sample["ground_truth"], "2")
        self.assertEqual(sample["source"], "toy")

    def test_record_to_rl_sample(self) -> None:
        record = {
            "prompt": "What is 6 * 7?",
            "solution": "42",
            "source": "toy_rl",
        }
        sample = record_to_rl_sample(record, source="ignored", difficulty="medium")
        self.assertIsNotNone(sample)
        self.assertEqual(sample["ground_truth"], "42")
        self.assertEqual(sample["source"], "toy_rl")
        self.assertEqual(sample["difficulty"], "medium")


if __name__ == "__main__":
    unittest.main()
