"""Embed processed chunks and load them into PostgreSQL with pgvector.

The script reads preprocessing JSONL in bounded batches, produces L2-normalized
``all-mpnet-base-v2`` vectors, and inserts them transactionally. Content hashes
make reruns idempotent: an already-loaded chunk is skipped rather than copied.

Database credentials must be supplied through ``--database-url`` or the
``DATABASE_URL`` environment variable; credentials are never stored in code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIMENSION = 768
INSERT_SQL = """
    INSERT INTO document_chunks (
        text,
        embedding,
        source_date,
        source_url,
        corpus_key,
        external_id,
        metadata,
        source_title,
        section_title,
        chunk_index,
        content_hash
    )
    VALUES (%s, %s::vector, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)
    ON CONFLICT (corpus_key, content_hash) DO NOTHING
"""


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records with clear file/line errors for malformed input."""
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
            required = {
                "text",
                "source_date",
                "source_url",
                "corpus_key",
                "external_id",
                "metadata",
                "source_title",
                "section_title",
                "chunk_index",
                "content_hash",
            }
            missing = required - record.keys()
            if missing:
                raise ValueError(f"Missing {sorted(missing)} on {path}:{line_number}")
            yield record


def batched(records: Iterator[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Consume an iterator in memory-bounded lists."""
    batch: list[dict[str, Any]] = []
    for record in records:
        batch.append(record)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def vector_literal(vector: Sequence[float]) -> str:
    """Serialize a numeric vector in pgvector's text input format."""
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


def embedding_device(requested_device: str | None) -> str | None:
    """Map the CLI's automatic mode to SentenceTransformer's default choice."""
    return None if requested_device == "auto" else requested_device


def load_schema(connection: psycopg.Connection[Any], schema_path: Path) -> None:
    """Apply the reviewed, idempotent schema in the current transaction."""
    connection.execute(schema_path.read_text(encoding="utf-8"))


def insert_batch(
    connection: psycopg.Connection[Any],
    chunks: list[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Insert one batch and return the number of newly created rows."""
    parameters = []
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        parameters.append(
            (
                chunk["text"],
                vector_literal(embedding),
                chunk["source_date"],
                chunk["source_url"],
                chunk["corpus_key"],
                chunk["external_id"],
                json.dumps(chunk["metadata"], ensure_ascii=False),
                chunk["source_title"],
                chunk["section_title"],
                chunk["chunk_index"],
                chunk["content_hash"],
            )
        )
    with connection.cursor() as cursor:
        cursor.executemany(INSERT_SQL, parameters)
        return max(cursor.rowcount, 0)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use the cached embedding model without remote metadata checks.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--initialize-schema",
        action="store_true",
        help="Apply db/schema.sql before inserting chunks.",
    )
    parser.add_argument("--schema", type=Path, default=Path("db/schema.sql"))
    return parser.parse_args()


def main() -> None:
    """Embed and insert all input chunks, committing each completed batch."""
    load_dotenv()
    args = parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL or pass --database-url")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")

    model = SentenceTransformer(
        args.model,
        device=embedding_device(args.device),
        local_files_only=args.local_files_only,
    )
    if model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
        raise SystemExit(
            f"Model dimension is {model.get_sentence_embedding_dimension()}, "
            f"but schema requires {EMBEDDING_DIMENSION}"
        )

    total_read = 0
    total_inserted = 0
    with psycopg.connect(args.database_url) as connection:
        if args.initialize_schema:
            load_schema(connection, args.schema)
            connection.commit()

        for batch_number, chunk_batch in enumerate(
            batched(read_jsonl(args.input), args.batch_size), start=1
        ):
            embeddings = model.encode(
                [chunk["text"] for chunk in chunk_batch],
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            inserted = insert_batch(connection, chunk_batch, embeddings)
            connection.commit()
            total_read += len(chunk_batch)
            total_inserted += inserted
            print(
                f"Batch {batch_number}: read={len(chunk_batch)}, "
                f"inserted={inserted}"
            )

    print(f"Finished: read={total_read}, inserted={total_inserted}")


if __name__ == "__main__":
    main()
