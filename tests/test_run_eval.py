"""Unit tests for evaluation planning and resume identifiers."""

from __future__ import annotations

import unittest

from eval.run_eval import response_id, select_questions, validate_k_values


QUESTIONS = [
    {"id": "seen_001", "split": "seen"},
    {"id": "seen_002", "split": "seen"},
    {"id": "unseen_001", "split": "unseen"},
    {"id": "unseen_002", "split": "unseen"},
]


class EvaluationPlanningTests(unittest.TestCase):
    def test_selects_limit_independently_per_split(self) -> None:
        selected = select_questions(QUESTIONS, split=None, limit_per_split=1)
        self.assertEqual([item["id"] for item in selected], ["seen_001", "unseen_001"])

    def test_selects_one_named_split(self) -> None:
        selected = select_questions(QUESTIONS, split="unseen", limit_per_split=None)
        self.assertEqual([item["id"] for item in selected], ["unseen_001", "unseen_002"])

    def test_k_values_are_unique_and_sorted(self) -> None:
        self.assertEqual(validate_k_values([10, 1, 5, 1]), [1, 5, 10])

    def test_response_ids_are_stable(self) -> None:
        self.assertEqual(response_id("seen_001", "baseline"), "seen_001_baseline")
        self.assertEqual(response_id("seen_001", "rag", 3), "seen_001_rag_k3")


if __name__ == "__main__":
    unittest.main()
