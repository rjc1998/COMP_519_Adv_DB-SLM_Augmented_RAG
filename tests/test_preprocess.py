"""Focused unit tests for deterministic preprocessing behavior."""

from __future__ import annotations

import unittest

from ingest.preprocess import (
    NearDuplicateFilter,
    chunk_section,
    extract_blocks,
    normalized_words,
    split_oversized_block,
)


class ExtractBlocksTests(unittest.TestCase):
    def test_extracts_sections_and_removes_boilerplate(self) -> None:
        html = """
        <div class="mw-parser-output">
          <p>Useful introductory paragraph with enough words to retain.</p>
          <h2><span>Plot</span><span class="mw-editsection">[edit]</span></h2>
          <p>Grace investigates a mysterious series of deaths at a hotel.</p>
          <table><tr><td><p>Navigation text must not enter the corpus.</p></td></tr></table>
          <h2>References</h2><ol><li>A citation that should be removed.</li></ol>
        </div>
        """
        blocks = extract_blocks(html)
        self.assertEqual([block.section_title for block in blocks], ["Introduction", "Plot"])
        self.assertNotIn("Navigation", " ".join(block.text for block in blocks))


class ChunkSectionTests(unittest.TestCase):
    def test_overlap_is_carried_between_chunks(self) -> None:
        paragraphs = [
            " ".join(f"first{i}" for i in range(40)),
            " ".join(f"second{i}" for i in range(40)),
        ]
        chunks = list(chunk_section(paragraphs, target_words=40, max_words=60, overlap_words=20))
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[1].startswith("first20 first21"))

    def test_punctuation_delimited_tokens_obey_maximum(self) -> None:
        text = ",".join(f"token{i}" for i in range(500))
        pieces = split_oversized_block(text, max_words=220)
        self.assertEqual([len(normalized_words(piece)) for piece in pieces], [220, 220, 60])


class NearDuplicateTests(unittest.TestCase):
    def test_exact_and_near_duplicates_are_rejected(self) -> None:
        deduplicator = NearDuplicateFilter(threshold=0.75, shingle_size=2)
        original = "alpha beta gamma delta epsilon zeta eta theta"
        near_copy = "alpha beta gamma delta epsilon zeta eta iota"
        self.assertTrue(deduplicator.accept(original)[0])
        self.assertFalse(deduplicator.accept(original)[0])
        self.assertFalse(deduplicator.accept(near_copy)[0])


if __name__ == "__main__":
    unittest.main()
