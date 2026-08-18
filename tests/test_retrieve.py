"""Unit tests for vector retrieval validation without model/database access."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

from pipeline.retrieve import VectorRetriever


class VectorRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        # Construct without __init__ so unit tests do not load a model.
        self.retriever = object.__new__(VectorRetriever)
        self.retriever.model = Mock()

    def test_rejects_blank_query_before_encoding(self) -> None:
        with self.assertRaisesRegex(ValueError, "query must not be blank"):
            self.retriever.embed_query("   ")
        self.retriever.model.encode.assert_not_called()

    def test_rejects_k_outside_safety_range(self) -> None:
        for invalid_k in (0, 101):
            with self.subTest(k=invalid_k):
                with self.assertRaisesRegex(ValueError, "between 1 and 100"):
                    self.retriever.retrieve("valid question", invalid_k)


if __name__ == "__main__":
    unittest.main()
