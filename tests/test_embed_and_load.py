"""Unit tests for ingestion validation that do not require a live database."""

from __future__ import annotations

import math
import unittest

from ingest.embed_and_load import EMBEDDING_DIMENSION, batched, vector_literal


class BatchTests(unittest.TestCase):
    def test_preserves_partial_final_batch(self) -> None:
        records = ({"value": value} for value in range(5))
        self.assertEqual([len(batch) for batch in batched(records, 2)], [2, 2, 1])


class VectorLiteralTests(unittest.TestCase):
    def test_accepts_unit_vector(self) -> None:
        vector = [0.0] * EMBEDDING_DIMENSION
        vector[0] = 1.0
        literal = vector_literal(vector)
        self.assertTrue(literal.startswith("[1,"))

    def test_rejects_wrong_dimension(self) -> None:
        with self.assertRaises(ValueError):
            vector_literal([1.0])

    def test_rejects_unnormalized_vector(self) -> None:
        vector = [1 / math.sqrt(2)] * EMBEDDING_DIMENSION
        with self.assertRaises(ValueError):
            vector_literal(vector)


if __name__ == "__main__":
    unittest.main()
