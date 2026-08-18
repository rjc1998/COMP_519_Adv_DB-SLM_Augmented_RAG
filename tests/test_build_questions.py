"""Tests for external question prompt rendering and schema validation."""

from __future__ import annotations

import unittest

from eval.build_questions import render_prompt, validate_question_file


class PromptRenderTests(unittest.TestCase):
    def test_replaces_all_placeholders(self) -> None:
        template = "{{QUESTIONS_PER_SPLIT}} {{SEEN_EVIDENCE_JSON}} {{UNSEEN_EVIDENCE_JSON}}"
        rendered = render_prompt(template, 10, [{"chunk_id": 1}], [{"chunk_id": 2}])
        self.assertNotIn("{{", rendered)
        self.assertIn('"chunk_id": 1', rendered)


class QuestionValidationTests(unittest.TestCase):
    def test_accepts_valid_seen_and_unseen_questions(self) -> None:
        payload = {
            "seen": [
                {
                    "id": "seen_001",
                    "split": "seen",
                    "question": "Who led Alpha Team?",
                    "reference_answer": "Albert Wesker led Alpha Team.",
                    "fact_date": "1996-03-22",
                    "evidence_chunk_ids": [1],
                    "source_urls": ["https://example.test/seen"],
                }
            ],
            "unseen": [
                {
                    "id": "unseen_001",
                    "split": "unseen",
                    "question": "What does Requiem's Q become?",
                    "reference_answer": "It becomes the number 9.",
                    "fact_date": "2025-06-06",
                    "evidence_chunk_ids": [2],
                    "source_urls": ["https://example.test/unseen"],
                }
            ],
        }
        self.assertEqual(validate_question_file(payload, {1, 2}, 1), [])

    def test_rejects_split_date_mismatch_and_unknown_chunk(self) -> None:
        payload = {
            "seen": [],
            "unseen": [
                {
                    "id": "unseen_001",
                    "split": "unseen",
                    "question": "A question?",
                    "reference_answer": "An answer.",
                    "fact_date": "2022-01-01",
                    "evidence_chunk_ids": [999],
                    "source_urls": ["https://example.test/source"],
                }
            ],
        }
        errors = validate_question_file(payload, {1, 2})
        self.assertTrue(any("not post-cutoff" in error for error in errors))
        self.assertTrue(any("unknown chunks" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
