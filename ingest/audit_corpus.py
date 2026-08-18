"""Audit one loaded corpus without exposing database credentials."""
from __future__ import annotations
import argparse
import json
import os
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

AUDIT_SQL = """
SELECT
    corpus_key,
    count(*) AS chunks,
    count(DISTINCT external_id) AS documents,
    min(source_date) AS first_source_date,
    max(source_date) AS last_source_date,
    count(*) FILTER (WHERE metadata->>'era' = 'seen') AS seen_chunks,
    count(*) FILTER (WHERE metadata->>'era' = 'unseen') AS unseen_chunks,
    count(*) FILTER (WHERE jsonb_array_length(COALESCE(metadata->'cwes', '[]')) > 0) AS chunks_with_cwe,
    min(vector_dims(embedding)) AS min_dimensions,
    max(vector_dims(embedding)) AS max_dimensions,
    min(vector_norm(embedding)) AS min_norm,
    max(vector_norm(embedding)) AS max_norm,
    count(DISTINCT content_hash) AS unique_hashes
FROM document_chunks
WHERE corpus_key = %s
GROUP BY corpus_key
"""


def parse_args() -> argparse.Namespace:
    """Parse corpus and database settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-key", default="cisa_kev")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    return parser.parse_args()


def main() -> None:
    """Print machine-readable aggregate corpus validation."""
    load_dotenv(); args = parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL or pass --database-url")
    with psycopg.connect(args.database_url, row_factory=dict_row) as connection:
        row = connection.execute(AUDIT_SQL, (args.corpus_key,)).fetchone()
    if not row:
        raise SystemExit(f"Corpus {args.corpus_key!r} has no rows")
    serializable = {key: (float(value) if key.endswith("norm") else value.isoformat() if hasattr(value, "isoformat") else value) for key, value in row.items()}
    print(json.dumps(serializable, indent=2))


if __name__ == "__main__": main()
