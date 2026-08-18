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
        text="CISA requires organizations to apply vendor mitigations by 2025-01-31.",
        similarity=0.75,
        source_date="2026-01-01",
        source_url="https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
        source_title="CVE-2025-0001 — Example Gateway",
        section_title="CISA required response",
        chunk_index=0,
        corpus_key="cisa_kev",
        external_id="CVE-2025-0001",
        metadata={"era": "unseen", "vendor": "Example"},
    )


class PromptTests(unittest.TestCase):
    def test_baseline_contains_no_evidence(self) -> None:
        prompt = build_prompt("What changed?", "baseline")
        self.assertNotIn("Evidence:", prompt)
        self.assertIn("existing knowledge", prompt)

    def test_rag_contains_labeled_evidence_and_question(self) -> None:
        prompt = build_prompt("What changed?", "rag", [sample_chunk()])
        self.assertIn("Evidence:", prompt)
        self.assertIn("[1] Source: CVE-2025-0001 — Example Gateway — CISA required response", prompt)
        self.assertIn("Question: What changed?", prompt)

    def test_rag_requires_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires at least one"):
            build_prompt("What changed?", "rag", [])

    def test_format_context_preserves_url(self) -> None:
        self.assertIn("https://www.cisa.gov/known-exploited-vulnerabilities-catalog", format_context([sample_chunk()]))


if __name__ == "__main__":
    unittest.main()
