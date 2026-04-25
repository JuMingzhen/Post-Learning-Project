from __future__ import annotations

import unittest

from math_reasoning_posttrain.rewards import (
    aggregate_reward,
    correctness_reward,
    format_reward,
    length_termination_reward,
)


class RewardTests(unittest.TestCase):
    def test_correctness_reward(self) -> None:
        rewards = correctness_reward(
            completions=[r"Reasoning: ...\nFinal Answer: \boxed{4}"],
            ground_truth=["4"],
        )
        self.assertEqual(rewards, [1.0])

    def test_format_reward(self) -> None:
        rewards = format_reward(
            completions=[r"Reasoning: Add.\nFinal Answer: \boxed{4}"],
        )
        self.assertEqual(rewards, [0.25])

    def test_length_reward_penalizes_short_answers(self) -> None:
        rewards = length_termination_reward(
            completions=[r"Reasoning: short. Final Answer: \boxed{4}"],
            min_words=20,
        )
        self.assertEqual(rewards, [-0.2])

    def test_aggregate_reward_is_positive_for_good_answer(self) -> None:
        reward = aggregate_reward(
            completions=[r"Reasoning: We add two and two to get four. Final Answer: \boxed{4}."],
            ground_truth=["4"],
        )
        self.assertGreater(reward[0], 0.0)


if __name__ == "__main__":
    unittest.main()

