"""Unit tests for baseline and RAG prompt construction."""

from __future__ import annotations

import unittest

from pipeline.generate import build_prompt, format_context
from pipeline.retrieve import RetrievedChunk


def sample_chunk() -> RetrievedChunk:
    """Return deterministic provenance used by prompt tests."""
    return RetrievedChunk(
        rank=1,
        chunk_id=42,
        text="The announcement teaser changes the letter Q into the number 9.",
        similarity=0.75,
        source_date="2026-01-01",
        source_url="https://example.test/requiem",
        source_title="Resident Evil Requiem",
        section_title="Marketing",
        chunk_index=0,
    )


class PromptTests(unittest.TestCase):
    def test_baseline_contains_no_evidence(self) -> None:
        prompt = build_prompt("What changed?", "baseline")
        self.assertNotIn("Evidence:", prompt)
        self.assertIn("existing knowledge", prompt)

    def test_rag_contains_labeled_evidence_and_question(self) -> None:
        prompt = build_prompt("What changed?", "rag", [sample_chunk()])
        self.assertIn("Evidence:", prompt)
        self.assertIn("[1] Source: Resident Evil Requiem — Marketing", prompt)
        self.assertIn("Question: What changed?", prompt)

    def test_rag_requires_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires at least one"):
            build_prompt("What changed?", "rag", [])

    def test_format_context_preserves_url(self) -> None:
        self.assertIn("https://example.test/requiem", format_context([sample_chunk()]))


if __name__ == "__main__":
    unittest.main()
