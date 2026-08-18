"""Unit tests for manual judge prompt and output validation."""

from __future__ import annotations

import unittest

from eval.score import render_judge_prompt, validate_judge_payload


RECORD = {
    "response_id": "unseen_001_rag_k5",
    "question_id": "unseen_001",
    "question": "What does the Q become?",
    "reference_answer": "The Q becomes 9.",
    "answer": "It becomes 9 [1].",
    "mode": "rag",
    "k": 5,
}


class JudgePromptTests(unittest.TestCase):
    def test_prompt_omits_condition_labels(self) -> None:
        prompt = render_judge_prompt("{{JUDGE_ITEMS_JSON}}", [RECORD])
        self.assertNotIn('"mode"', prompt)
        self.assertNotIn('"k"', prompt)
        self.assertIn('"candidate_answer"', prompt)


class JudgeValidationTests(unittest.TestCase):
    def test_accepts_complete_valid_payload(self) -> None:
        payload = {
            "scores": [
                {
                    "response_id": "unseen_001_rag_k5",
                    "score": 5,
                    "rationale": "The answer exactly matches the reference fact.",
                }
            ]
        }
        indexed, errors = validate_judge_payload(payload, {"unseen_001_rag_k5"})
        self.assertEqual(errors, [])
        self.assertEqual(indexed["unseen_001_rag_k5"]["score"], 5)

    def test_rejects_missing_id_and_out_of_range_score(self) -> None:
        payload = {
            "scores": [
                {
                    "response_id": "unexpected",
                    "score": 6,
                    "rationale": "Invalid score.",
                }
            ]
        }
        _, errors = validate_judge_payload(payload, {"expected"})
        self.assertTrue(any("unexpected response_id" in error for error in errors))
        self.assertTrue(any("integer from 1 to 5" in error for error in errors))
        self.assertTrue(any("missing response IDs" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
