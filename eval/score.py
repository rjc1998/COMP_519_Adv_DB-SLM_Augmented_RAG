"""Compute cosine scores and support manual ChatGPT answer judging.

The evaluation harness writes one JSONL record per generated answer. This
module can add local reference-answer cosine similarity, export manageable
manual judge prompts, validate ChatGPT's returned JSON, and merge validated
judge scores back into the response records.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_JUDGE_TEMPLATE = Path("eval/judge_prompt.md")
REQUIRED_RESPONSE_FIELDS = {
    "response_id",
    "question_id",
    "question",
    "reference_answer",
    "answer",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read response records with clear line-numbered errors."""
    records = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
            missing = REQUIRED_RESPONSE_FIELDS - record.keys()
            if missing:
                raise ValueError(f"Missing {sorted(missing)} on {path}:{line_number}")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write JSONL atomically enough for a single-process school workflow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def cosine_scores(
    records: list[dict[str, Any]],
    model: SentenceTransformer,
    batch_size: int = 32,
) -> list[float]:
    """Compute normalized embedding cosine similarity for each answer pair."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not records:
        return []
    references = model.encode(
        [record["reference_answer"] for record in records],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    answers = model.encode(
        [record["answer"] for record in records],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [float(value) for value in np.sum(references * answers, axis=1)]


def judge_items(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Remove condition labels and metadata that could bias the manual judge."""
    return [
        {
            "response_id": str(record["response_id"]),
            "question": str(record["question"]),
            "reference_answer": str(record["reference_answer"]),
            "candidate_answer": str(record["answer"]),
        }
        for record in records
    ]


def render_judge_prompt(template: str, records: list[dict[str, Any]]) -> str:
    """Fill the judge template with a bias-reduced response batch."""
    placeholder = "{{JUDGE_ITEMS_JSON}}"
    if placeholder not in template:
        raise ValueError(f"Judge template is missing {placeholder}")
    rendered = template.replace(
        placeholder,
        json.dumps(judge_items(records), indent=2, ensure_ascii=False),
    )
    if placeholder in rendered:
        raise ValueError("Judge prompt contains an unfilled placeholder")
    return rendered


def batched(records: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Yield deterministic judge batches."""
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(records), size):
        yield records[start : start + size]


def validate_judge_payload(
    payload: dict[str, Any],
    expected_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Validate one returned judge batch and return scores indexed by ID."""
    errors: list[str] = []
    if set(payload) != {"scores"} or not isinstance(payload.get("scores"), list):
        return {}, ["top-level JSON must contain only a 'scores' array"]

    indexed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(payload["scores"]):
        location = f"scores[{index}]"
        if not isinstance(item, dict) or set(item) != {
            "response_id",
            "score",
            "rationale",
        }:
            errors.append(
                f"{location} must contain response_id, score, and rationale only"
            )
            continue
        response_id = item["response_id"]
        if not isinstance(response_id, str):
            errors.append(f"{location}.response_id must be a string")
            continue
        if response_id in indexed:
            errors.append(f"duplicate response_id: {response_id}")
        if response_id not in expected_ids:
            errors.append(f"unexpected response_id: {response_id}")
        if not isinstance(item["score"], int) or not 1 <= item["score"] <= 5:
            errors.append(f"{location}.score must be an integer from 1 to 5")
        rationale = item["rationale"]
        if not isinstance(rationale, str) or not rationale.strip():
            errors.append(f"{location}.rationale must not be blank")
        elif len(rationale.split()) > 30:
            errors.append(f"{location}.rationale exceeds 30 words")
        indexed[response_id] = item

    missing = expected_ids - indexed.keys()
    if missing:
        errors.append(f"missing response IDs: {sorted(missing)}")
    return indexed, errors


def build_parser() -> argparse.ArgumentParser:
    """Build the scoring and manual-judge command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    cosine = subparsers.add_parser("cosine", help="Add cosine similarity scores.")
    cosine.add_argument("input", type=Path)
    cosine.add_argument("output", type=Path)
    cosine.add_argument("--model", default=MODEL_NAME)
    cosine.add_argument("--batch-size", type=int, default=32)
    cosine.add_argument("--local-files-only", action="store_true")

    export = subparsers.add_parser("export-judge", help="Write ChatGPT judge batches.")
    export.add_argument("input", type=Path)
    export.add_argument("output_dir", type=Path)
    export.add_argument("--batch-size", type=int, default=25)
    export.add_argument("--template", type=Path, default=DEFAULT_JUDGE_TEMPLATE)

    validate = subparsers.add_parser("validate-judge", help="Validate one judge batch.")
    validate.add_argument("prompt_input", type=Path, help="Original response JSONL.")
    validate.add_argument("judge_output", type=Path)
    validate.add_argument(
        "--batch-number",
        type=int,
        required=True,
        help="One-based batch represented by judge_output.",
    )
    validate.add_argument("--batch-size", type=int, default=25)

    merge = subparsers.add_parser("merge-judge", help="Merge all validated judge JSON files.")
    merge.add_argument("input", type=Path, help="Cosine-scored response JSONL.")
    merge.add_argument("judge_dir", type=Path)
    merge.add_argument("output", type=Path)
    return parser


def main() -> None:
    """Execute local cosine scoring or the manual judge workflow."""
    args = build_parser().parse_args()

    if args.command == "cosine":
        records = read_jsonl(args.input)
        model = SentenceTransformer(
            args.model,
            local_files_only=args.local_files_only,
        )
        scores = cosine_scores(records, model, args.batch_size)
        for record, score in zip(records, scores, strict=True):
            record["cosine_similarity"] = score
        write_jsonl(args.output, records)
        print(f"Wrote {len(records)} cosine-scored responses to {args.output}")
        return

    if args.command == "export-judge":
        records = read_jsonl(args.input)
        template = args.template.read_text(encoding="utf-8")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        batch_count = 0
        for batch_count, batch in enumerate(batched(records, args.batch_size), start=1):
            output = args.output_dir / f"judge_batch_{batch_count:03d}.md"
            output.write_text(render_judge_prompt(template, batch), encoding="utf-8")
        print(f"Wrote {batch_count} ChatGPT judge batches to {args.output_dir}")
        return

    if args.command == "validate-judge":
        if args.batch_number <= 0:
            raise SystemExit("--batch-number must be positive")
        records = read_jsonl(args.prompt_input)
        start = (args.batch_number - 1) * args.batch_size
        batch = records[start : start + args.batch_size]
        if not batch:
            raise SystemExit("--batch-number is outside the response range")
        expected = {str(record["response_id"]) for record in batch}
        payload = json.loads(args.judge_output.read_text(encoding="utf-8"))
        _, errors = validate_judge_payload(payload, expected)
        if errors:
            print("Validation failed:")
            for error in errors:
                print(f"- {error}")
            raise SystemExit(1)
        print(f"Valid judge batch with {len(expected)} scores")
        return

    records = read_jsonl(args.input)
    expected_ids = {str(record["response_id"]) for record in records}
    all_scores: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for judge_path in sorted(args.judge_dir.glob("*.json")):
        payload = json.loads(judge_path.read_text(encoding="utf-8"))
        batch_ids = {
            str(item.get("response_id"))
            for item in payload.get("scores", [])
            if isinstance(item, dict)
        }
        indexed, batch_errors = validate_judge_payload(payload, batch_ids)
        errors.extend(f"{judge_path.name}: {error}" for error in batch_errors)
        overlap = all_scores.keys() & indexed.keys()
        if overlap:
            errors.append(f"{judge_path.name}: duplicate IDs across files: {sorted(overlap)}")
        all_scores.update(indexed)
    missing = expected_ids - all_scores.keys()
    unexpected = all_scores.keys() - expected_ids
    if missing:
        errors.append(f"missing scores across judge files: {sorted(missing)}")
    if unexpected:
        errors.append(f"unexpected scores across judge files: {sorted(unexpected)}")
    if errors:
        print("Merge validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    for record in records:
        judged = all_scores[str(record["response_id"])]
        record["llm_judge_score"] = judged["score"]
        record["llm_judge_rationale"] = judged["rationale"]
    write_jsonl(args.output, records)
    print(f"Merged {len(records)} judge scores into {args.output}")


if __name__ == "__main__":
    main()
