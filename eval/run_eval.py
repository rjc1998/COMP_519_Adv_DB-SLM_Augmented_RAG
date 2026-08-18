"""Run resumable baseline and RAG evaluations across configured k values.

Each question is answered once without context and once for every requested k.
The retriever runs only once at the largest k and smaller conditions reuse
prefixes of that ranked list. Each completed answer is appended and flushed
immediately, allowing an interrupted local Ollama sweep to resume safely.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Direct script execution places only eval/ on sys.path. Add the repository
# root so sibling pipeline modules resolve in both script and package usage.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.generate import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    build_prompt,
    call_ollama,
)
from pipeline.retrieve import MODEL_NAME, VectorRetriever


DEFAULT_K_VALUES = (1, 3, 5, 8, 10)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load structurally valid questions in seen-then-unseen order."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    # Database chunk membership was checked during build_questions validation;
    # here an empty set would create false unknown-ID errors, so validate the
    # run-critical structure directly.
    if set(payload) != {"seen", "unseen"}:
        raise ValueError("question JSON must contain seen and unseen arrays")
    questions = []
    for split in ("seen", "unseen"):
        for question in payload[split]:
            if question.get("split") != split:
                raise ValueError(f"Question {question.get('id')} has wrong split")
            questions.append(question)
    return questions


def select_questions(
    questions: list[dict[str, Any]],
    split: str | None,
    limit_per_split: int | None,
) -> list[dict[str, Any]]:
    """Apply deterministic pilot/subset controls without changing source data."""
    selected = []
    counts = {"seen": 0, "unseen": 0}
    for question in questions:
        question_split = question["split"]
        if split and question_split != split:
            continue
        if limit_per_split is not None and counts[question_split] >= limit_per_split:
            continue
        selected.append(question)
        counts[question_split] += 1
    return selected


def validate_k_values(k_values: list[int]) -> list[int]:
    """Return sorted unique k values after enforcing retrieval limits."""
    if not k_values:
        raise ValueError("at least one k value is required")
    if any(not 1 <= k <= 100 for k in k_values):
        raise ValueError("every k must be between 1 and 100")
    return sorted(set(k_values))


def response_id(question_id: str, mode: str, k: int = 0) -> str:
    """Build a stable identifier used for resume and manual judge merging."""
    if mode == "baseline":
        return f"{question_id}_baseline"
    if mode == "rag" and k > 0:
        return f"{question_id}_rag_k{k}"
    raise ValueError("invalid mode/k combination")


def completed_ids(path: Path) -> set[str]:
    """Read IDs already written by an earlier partial run."""
    if not path.exists():
        return set()
    ids = set()
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                identifier = record["response_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(f"Invalid prior result on {path}:{line_number}") from error
            if identifier in ids:
                raise ValueError(f"Duplicate prior response_id: {identifier}")
            ids.add(identifier)
    return ids


def make_record(
    question: dict[str, Any],
    identifier: str,
    mode: str,
    k: int,
    answer: str,
    generation_seconds: float,
    retrieval_seconds: float,
    chunks: list[Any],
    model: str,
) -> dict[str, Any]:
    """Create the common JSONL schema consumed by ``eval/score.py``."""
    return {
        "response_id": identifier,
        "question_id": question["id"],
        "split": question["split"],
        "fact_date": question["fact_date"],
        "question": question["question"],
        "reference_answer": question["reference_answer"],
        "reference_evidence_chunk_ids": question["evidence_chunk_ids"],
        "mode": mode,
        "k": k,
        "answer": answer,
        "model": model,
        "retrieval_seconds": round(retrieval_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "retrieved_chunks": [asdict(chunk) for chunk in chunks],
    }


def run_evaluation(
    questions: list[dict[str, Any]],
    k_values: list[int],
    output: Path,
    retriever: VectorRetriever,
    ollama_model: str,
    ollama_url: str,
    timeout: float,
    overwrite: bool = False,
    max_responses: int | None = None,
) -> tuple[int, int]:
    """Generate missing conditions and return ``(written, skipped)`` counts."""
    if overwrite:
        existing = set()
        file_mode = "w"
    else:
        existing = completed_ids(output)
        file_mode = "a"
    output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    with output.open(file_mode, encoding="utf-8") as output_file:
        for question in questions:
            baseline_id = response_id(question["id"], "baseline")
            if baseline_id in existing:
                skipped += 1
            elif max_responses is None or written < max_responses:
                prompt = build_prompt(question["question"], "baseline")
                started = time.perf_counter()
                answer = call_ollama(
                    prompt,
                    model=ollama_model,
                    api_url=ollama_url,
                    timeout=timeout,
                )
                record = make_record(
                    question,
                    baseline_id,
                    "baseline",
                    0,
                    answer,
                    time.perf_counter() - started,
                    0.0,
                    [],
                    ollama_model,
                )
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                written += 1
                print(f"[{written}] completed {baseline_id}")

            missing_k = [
                k for k in k_values if response_id(question["id"], "rag", k) not in existing
            ]
            skipped += len(k_values) - len(missing_k)
            if not missing_k or (max_responses is not None and written >= max_responses):
                continue

            retrieval_started = time.perf_counter()
            all_chunks = retriever.retrieve(question["question"], max(missing_k))
            retrieval_seconds = time.perf_counter() - retrieval_started
            for k in missing_k:
                if max_responses is not None and written >= max_responses:
                    break
                chunks = all_chunks[:k]
                identifier = response_id(question["id"], "rag", k)
                prompt = build_prompt(question["question"], "rag", chunks)
                generation_started = time.perf_counter()
                answer = call_ollama(
                    prompt,
                    model=ollama_model,
                    api_url=ollama_url,
                    timeout=timeout,
                )
                record = make_record(
                    question,
                    identifier,
                    "rag",
                    k,
                    answer,
                    time.perf_counter() - generation_started,
                    retrieval_seconds,
                    chunks,
                    ollama_model,
                )
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                written += 1
                print(f"[{written}] completed {identifier}")

    return written, skipped


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/questions/evaluation_questions.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/results/eval_responses.jsonl"),
    )
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--split", choices=("seen", "unseen"))
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--max-responses", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
    parser.add_argument("--embedding-model", default=MODEL_NAME)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser


def main() -> None:
    """Load configuration and run the selected evaluation subset."""
    load_dotenv()
    args = build_parser().parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL in .env or pass --database-url")
    if args.limit_per_split is not None and args.limit_per_split <= 0:
        raise SystemExit("--limit-per-split must be positive")
    if args.max_responses is not None and args.max_responses <= 0:
        raise SystemExit("--max-responses must be positive")
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")
    try:
        k_values = validate_k_values(args.ks)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    questions = select_questions(
        load_questions(args.questions),
        args.split,
        args.limit_per_split,
    )
    if not questions:
        raise SystemExit("No questions selected")

    retriever = VectorRetriever(
        args.database_url,
        model_name=args.embedding_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    written, skipped = run_evaluation(
        questions,
        k_values,
        args.output,
        retriever,
        args.ollama_model,
        args.ollama_url,
        args.timeout,
        overwrite=args.overwrite,
        max_responses=args.max_responses,
    )
    print(f"Evaluation stopped/completed: written={written}, skipped={skipped}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
