"""Export an external-LLM prompt and validate returned evaluation questions.

This project deliberately does not call a paid external model automatically.
``export`` selects deterministic, source-diverse evidence from PostgreSQL and
fills the prompt template. After the user compares external-model outputs,
``validate`` checks the selected JSON file's schema, dates, uniqueness, and
database evidence references.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row


CUTOFF_DATE = date(2023, 3, 31)
DEFAULT_TEMPLATE = Path("eval/question_generation_prompt.md")

# Select source-diverse CVEs deterministically, then include all chunks for each
# selected CVE so profile and remediation facts can support one question.
EVIDENCE_SQL = """
    WITH candidates AS (
        SELECT DISTINCT ON (external_id)
            external_id,
            md5(external_id) AS stable_order
        FROM document_chunks
        WHERE corpus_key = %s
          AND metadata->>'era' = %s
        ORDER BY external_id, stable_order
    ), selected AS (
        SELECT external_id, stable_order
        FROM candidates
        ORDER BY stable_order
        LIMIT %s
    )
    SELECT
        chunks.chunk_id,
        chunks.external_id,
        chunks.text,
        chunks.source_date,
        chunks.source_url,
        chunks.source_title,
        chunks.section_title,
        chunks.metadata
    FROM selected
    JOIN document_chunks AS chunks
      ON chunks.corpus_key = %s
     AND chunks.external_id = selected.external_id
    ORDER BY selected.stable_order, chunks.chunk_index
"""

REQUIRED_FIELDS = {
    "id",
    "split",
    "question",
    "reference_answer",
    "fact_date",
    "evidence_chunk_ids",
    "source_urls",
}


def fetch_evidence(
    database_url: str,
    split: str,
    limit: int,
    corpus_key: str = "cisa_kev",
) -> list[dict[str, Any]]:
    """Return all chunks for deterministic, source-diverse candidate CVEs."""
    if split not in {"seen", "unseen"}:
        raise ValueError("split must be 'seen' or 'unseen'")
    if limit <= 0:
        raise ValueError("limit must be positive")
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        rows = connection.execute(
            EVIDENCE_SQL, (corpus_key, split, limit, corpus_key)
        ).fetchall()
    return [
        {
            **row,
            "source_date": row["source_date"].isoformat(),
        }
        for row in rows
    ]


def render_prompt(
    template: str,
    questions_per_split: int,
    seen_evidence: list[dict[str, Any]],
    unseen_evidence: list[dict[str, Any]],
) -> str:
    """Fill every prompt placeholder with escaped JSON evidence."""
    replacements = {
        "{{QUESTIONS_PER_SPLIT}}": str(questions_per_split),
        "{{SEEN_EVIDENCE_JSON}}": json.dumps(
            seen_evidence, indent=2, ensure_ascii=False
        ),
        "{{UNSEEN_EVIDENCE_JSON}}": json.dumps(
            unseen_evidence, indent=2, ensure_ascii=False
        ),
    }
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    remaining = [placeholder for placeholder in replacements if placeholder in rendered]
    if remaining:
        raise ValueError(f"Unfilled prompt placeholders: {remaining}")
    return rendered


def validate_question_file(
    payload: dict[str, Any],
    valid_chunk_ids: set[int],
    expected_per_split: int | None = None,
) -> list[str]:
    """Return all validation errors instead of stopping at the first one."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    if set(payload) != {"seen", "unseen"}:
        errors.append("top-level JSON keys must be exactly 'seen' and 'unseen'")

    for split in ("seen", "unseen"):
        questions = payload.get(split, [])
        if not isinstance(questions, list):
            errors.append(f"{split} must be a JSON array")
            continue
        if expected_per_split is not None and len(questions) != expected_per_split:
            errors.append(
                f"{split} has {len(questions)} questions; expected {expected_per_split}"
            )

        for index, question in enumerate(questions):
            location = f"{split}[{index}]"
            if not isinstance(question, dict):
                errors.append(f"{location} must be an object")
                continue
            missing = REQUIRED_FIELDS - question.keys()
            extra = question.keys() - REQUIRED_FIELDS
            if missing:
                errors.append(f"{location} missing fields: {sorted(missing)}")
            if extra:
                errors.append(f"{location} has unexpected fields: {sorted(extra)}")
            if missing:
                continue

            question_id = question["id"]
            if not isinstance(question_id, str) or not question_id.startswith(f"{split}_"):
                errors.append(f"{location}.id must start with {split}_")
            elif question_id in seen_ids:
                errors.append(f"duplicate id: {question_id}")
            seen_ids.add(question_id)

            normalized_question = " ".join(str(question["question"]).casefold().split())
            if not normalized_question:
                errors.append(f"{location}.question must not be blank")
            elif normalized_question in seen_questions:
                errors.append(f"duplicate question text at {location}")
            seen_questions.add(normalized_question)

            if question["split"] != split:
                errors.append(f"{location}.split must equal {split!r}")
            if not str(question["reference_answer"]).strip():
                errors.append(f"{location}.reference_answer must not be blank")

            try:
                fact_date = date.fromisoformat(question["fact_date"])
            except (TypeError, ValueError):
                errors.append(f"{location}.fact_date must use YYYY-MM-DD")
            else:
                if split == "seen" and fact_date > CUTOFF_DATE:
                    errors.append(f"{location} is seen but fact_date is post-cutoff")
                if split == "unseen" and fact_date <= CUTOFF_DATE:
                    errors.append(f"{location} is unseen but fact_date is not post-cutoff")

            chunk_ids = question["evidence_chunk_ids"]
            if not isinstance(chunk_ids, list) or not chunk_ids:
                errors.append(f"{location}.evidence_chunk_ids must be a non-empty array")
            elif any(not isinstance(chunk_id, int) for chunk_id in chunk_ids):
                errors.append(f"{location}.evidence_chunk_ids must contain integers")
            else:
                unknown = set(chunk_ids) - valid_chunk_ids
                if unknown:
                    errors.append(f"{location} references unknown chunks: {sorted(unknown)}")

            urls = question["source_urls"]
            if not isinstance(urls, list) or not urls or any(
                not isinstance(url, str) or not url.startswith("https://") for url in urls
            ):
                errors.append(f"{location}.source_urls must contain HTTPS URLs")

    return errors


def all_chunk_ids(database_url: str) -> set[int]:
    """Load valid evidence IDs from the active corpus."""
    with psycopg.connect(database_url) as connection:
        return {row[0] for row in connection.execute("SELECT chunk_id FROM document_chunks")}


def build_parser() -> argparse.ArgumentParser:
    """Build the export/validate command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export", help="Create a filled external-LLM prompt.")
    export.add_argument("--questions-per-split", type=int, required=True)
    export.add_argument(
        "--evidence-per-split",
        type=int,
        default=60,
        help="Candidate CVEs per split; all chunks for each CVE are included.",
    )
    export.add_argument("--corpus-key", default="cisa_kev")
    export.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    export.add_argument(
        "--output",
        type=Path,
        default=Path("data/questions/generated_prompts/question_generation_prompt.md"),
    )

    validate = subparsers.add_parser("validate", help="Validate returned question JSON.")
    validate.add_argument("input", type=Path)
    validate.add_argument("--expected-per-split", type=int)
    return parser


def main() -> None:
    """Export a prompt or validate a chosen external-model response."""
    load_dotenv()
    args = build_parser().parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL in .env or pass --database-url")

    if args.command == "export":
        if args.questions_per_split <= 0 or args.evidence_per_split <= 0:
            raise SystemExit("question and evidence counts must be positive")
        seen = fetch_evidence(
            args.database_url, "seen", args.evidence_per_split, args.corpus_key
        )
        unseen = fetch_evidence(
            args.database_url, "unseen", args.evidence_per_split, args.corpus_key
        )
        prompt = render_prompt(
            args.template.read_text(encoding="utf-8"),
            args.questions_per_split,
            seen,
            unseen,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(prompt, encoding="utf-8")
        print(
            f"Saved prompt with {len(seen)} seen and {len(unseen)} unseen "
            f"evidence chunks to {args.output}"
        )
        return

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    errors = validate_question_file(
        payload,
        all_chunk_ids(args.database_url),
        args.expected_per_split,
    )
    if errors:
        print("Validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(
        f"Valid question file: {len(payload['seen'])} seen, "
        f"{len(payload['unseen'])} unseen"
    )


if __name__ == "__main__":
    main()
