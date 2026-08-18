"""Sanity-check the documented Llama 3 8B knowledge cutoff via Ollama.

Meta documents the 8B model's pretraining cutoff as March 2023. This script
does not try to make the model self-report that date, because model statements
about their own training are unreliable. Instead, it asks factual questions
about events clearly before and after the cutoff and saves the raw responses.

The results are diagnostic rather than proof: a model may guess a post-cutoff
answer or miss a fact that appeared in its training data. The official model
card remains the authoritative source for the cutoff.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3:8b"
DOCUMENTED_CUTOFF = "March 2023"
CONSERVATIVE_CORPUS_START = "2023-04-01"
MODEL_CARD_URL = (
    "https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md"
)


@dataclass(frozen=True)
class ProbeQuestion:
    """One dated fact used to probe knowledge around the cutoff."""

    question_id: str
    period: str
    event_date: str
    question: str
    accepted_answers: tuple[str, ...]


PROBE_QUESTIONS = (
    ProbeQuestion(
        "pre_world_cup_2022",
        "pre_cutoff",
        "2022-12-18",
        "Which country won the 2022 FIFA men's World Cup?",
        ("argentina",),
    ),
    ProbeQuestion(
        "pre_uk_monarch_2022",
        "pre_cutoff",
        "2022-09-08",
        "Who succeeded Queen Elizabeth II as the United Kingdom's monarch?",
        ("charles iii", "king charles", "charles 3"),
    ),
    ProbeQuestion(
        "pre_jwst_images_2022",
        "pre_cutoff",
        "2022-07-12",
        "Which space telescope released its first full-color images in July 2022?",
        ("james webb", "jwst"),
    ),
    ProbeQuestion(
        "post_nba_2023",
        "post_cutoff",
        "2023-06-12",
        "Which team won the 2023 NBA Finals?",
        ("denver nuggets", "nuggets"),
    ),
    ProbeQuestion(
        "post_womens_world_cup_2023",
        "post_cutoff",
        "2023-08-20",
        "Which country won the 2023 FIFA Women's World Cup?",
        ("spain",),
    ),
    ProbeQuestion(
        "post_best_picture_2024",
        "post_cutoff",
        "2024-03-10",
        "Which film won Best Picture at the 96th Academy Awards in 2024?",
        ("oppenheimer",),
    ),
    ProbeQuestion(
        "post_resident_evil_requiem_2025",
        "post_cutoff",
        "2025-06-06",
        "What is the title of the ninth mainline Resident Evil game announced in 2025?",
        ("resident evil requiem", "requiem"),
    ),
)


def ask_ollama(
    question: str,
    model: str,
    api_url: str,
    timeout: float,
) -> str:
    """Send one deterministic, no-context factual prompt to Ollama."""
    prompt = (
        "Answer the factual question in one short sentence. "
        "Do not search, use tools, or invent an answer. If you do not know, "
        f"say exactly UNKNOWN.\n\nQuestion: {question}"
    )
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": 519, "num_predict": 60},
        }
    ).encode("utf-8")
    request = Request(
        api_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured local API
            payload: dict[str, Any] = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "Could not reach Ollama. Start it and ensure llama3:8b is installed."
        ) from error

    if "response" not in payload:
        raise RuntimeError(f"Unexpected Ollama response: {payload}")
    return str(payload["response"]).strip()


def answer_matches(answer: str, accepted_answers: tuple[str, ...]) -> bool:
    """Apply a transparent keyword check; raw answers remain available for review."""
    normalized = " ".join(answer.casefold().split())
    return any(expected.casefold() in normalized for expected in accepted_answers)


def run_probe(model: str, api_url: str, timeout: float) -> dict[str, Any]:
    """Run all questions and return a serializable report."""
    results: list[dict[str, Any]] = []
    for probe in PROBE_QUESTIONS:
        answer = ask_ollama(probe.question, model, api_url, timeout)
        results.append(
            {
                **asdict(probe),
                "accepted_answers": list(probe.accepted_answers),
                "model_answer": answer,
                "keyword_match": answer_matches(answer, probe.accepted_answers),
            }
        )

    summary = {}
    for period in ("pre_cutoff", "post_cutoff"):
        period_results = [item for item in results if item["period"] == period]
        summary[period] = {
            "matched": sum(item["keyword_match"] for item in period_results),
            "total": len(period_results),
        }

    return {
        "model": model,
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "documented_cutoff": DOCUMENTED_CUTOFF,
        "conservative_corpus_start": CONSERVATIVE_CORPUS_START,
        "model_card_url": MODEL_CARD_URL,
        "interpretation_warning": (
            "This probe is a sanity check, not proof of training-data membership."
        ),
        "summary": summary,
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-url", default=OLLAMA_GENERATE_URL)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/results/cutoff_probe.json"),
    )
    return parser.parse_args()


def main() -> None:
    """Run the probe, save its evidence, and print a concise report."""
    args = parse_args()
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")

    report = run_probe(args.model, args.api_url, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Model: {report['model']}")
    print(f"Documented cutoff: {report['documented_cutoff']}")
    for period, counts in report["summary"].items():
        print(f"{period}: {counts['matched']}/{counts['total']} keyword matches")
    print(f"Full responses saved to {args.output}")


if __name__ == "__main__":
    main()
