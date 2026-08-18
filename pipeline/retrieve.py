"""Retrieve semantically similar corpus chunks from PostgreSQL/pgvector.

The query is embedded with the same normalized ``all-mpnet-base-v2`` model
used during ingestion. PostgreSQL ranks chunks using pgvector cosine distance;
the returned similarity is ``1 - cosine_distance`` for easier interpretation.

Version 1 intentionally implements vector-only retrieval. Hybrid BM25/vector
retrieval remains the guide's explicitly deferred stretch goal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIMENSION = 768
RETRIEVAL_SQL = """
    SELECT
        chunk_id,
        corpus_key,
        external_id,
        metadata,
        text,
        source_date,
        source_url,
        source_title,
        section_title,
        chunk_index,
        1 - (embedding <=> %s::vector) AS similarity
    FROM document_chunks
    WHERE corpus_key = %s
    ORDER BY
        CASE WHEN external_id = %s THEN 0 ELSE 1 END,
        embedding <=> %s::vector
    LIMIT %s
"""
CVE_ID_RE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)


def extract_cve_id(query: str) -> str | None:
    """Return a normalized CVE identifier explicitly present in a query."""
    match = CVE_ID_RE.search(query)
    return match.group(0).upper() if match else None


def embedding_device(requested_device: str | None) -> str | None:
    """Map the CLI's automatic mode to SentenceTransformer's default choice."""
    return None if requested_device == "auto" else requested_device


def vector_literal(vector: Sequence[float]) -> str:
    """Validate and serialize a normalized query vector for pgvector."""
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, received {len(vector)}"
        )
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding contains a non-finite value")
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(f"Embedding is not L2-normalized (norm={norm:.6f})")
    return "[" + ",".join(format(value, ".9g") for value in values) + "]"


@dataclass(frozen=True)
class RetrievedChunk:
    """One ranked context passage and the provenance needed to cite it."""

    rank: int
    chunk_id: int
    text: str
    similarity: float
    source_date: str
    source_url: str
    source_title: str
    section_title: str | None
    chunk_index: int
    corpus_key: str
    external_id: str
    metadata: dict[str, Any]


class VectorRetriever:
    """Embed questions and perform vector-only nearest-neighbor retrieval."""

    def __init__(
        self,
        database_url: str,
        model_name: str = MODEL_NAME,
        device: str = "auto",
        local_files_only: bool = False,
        corpus_key: str = "cisa_kev",
    ) -> None:
        if not database_url:
            raise ValueError("database_url must not be empty")
        self.database_url = database_url
        self.corpus_key = corpus_key.strip()
        if not self.corpus_key:
            raise ValueError("corpus_key must not be blank")
        self.model = SentenceTransformer(
            model_name,
            device=embedding_device(device),
            local_files_only=local_files_only,
        )
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Model dimension is {dimension}, but database requires "
                f"{EMBEDDING_DIMENSION}"
            )

    def embed_query(self, query: str) -> str:
        """Return a validated, normalized pgvector literal for one question."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be blank")
        embedding = self.model.encode(
            cleaned_query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector_literal(embedding)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Return the ``k`` closest chunks ordered from most to least similar."""
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        query_vector = self.embed_query(query)
        exact_cve_id = extract_cve_id(query)

        with psycopg.connect(self.database_url, row_factory=dict_row) as connection:
            rows: list[dict[str, Any]] = connection.execute(
                RETRIEVAL_SQL,
                (query_vector, self.corpus_key, exact_cve_id, query_vector, k),
            ).fetchall()

        return [
            RetrievedChunk(
                rank=rank,
                chunk_id=row["chunk_id"],
                corpus_key=row["corpus_key"],
                external_id=row["external_id"],
                metadata=row["metadata"],
                text=row["text"],
                similarity=float(row["similarity"]),
                source_date=row["source_date"].isoformat(),
                source_url=row["source_url"],
                source_title=row["source_title"],
                section_title=row["section_title"],
                chunk_index=row["chunk_index"],
            )
            for rank, row in enumerate(rows, start=1)
        ]


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Natural-language retrieval question.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--corpus-key", default="cisa_kev")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use the cached embedding model without remote metadata checks.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args()


def main() -> None:
    """Run one query and display ranked passages or machine-readable JSON."""
    load_dotenv()
    args = parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL in .env or pass --database-url")

    retriever = VectorRetriever(
        database_url=args.database_url,
        model_name=args.model,
        device=args.device,
        local_files_only=args.local_files_only,
        corpus_key=args.corpus_key,
    )
    results = retriever.retrieve(args.query, args.k)

    if args.as_json:
        print(json.dumps([asdict(result) for result in results], indent=2, ensure_ascii=False))
        return

    for result in results:
        print(
            f"[{result.rank}] similarity={result.similarity:.4f} | "
            f"{result.source_title} — {result.section_title or 'Introduction'}"
        )
        print(f"    {result.source_url}")
        print(f"    {result.text}\n")


if __name__ == "__main__":
    main()
