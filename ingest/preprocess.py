"""Clean, section-chunk, and deduplicate raw Resident Evil wiki documents.

Input is the JSON Lines output from ``fetch_documents.py``. Output is another
JSON Lines file containing database-ready text chunks and provenance fields.
The implementation favors real wiki section and paragraph boundaries; it only
splits by words when one source paragraph is itself too large.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag


SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b[\w'-]+\b", flags=re.UNICODE)
SKIP_SECTIONS = {
    "sources",
    "references",
    "external links",
    "gallery",
    "navigation",
    "bibliography",
}
REMOVE_SELECTORS = (
    "script, style, noscript, figure, .mw-editsection, .reference, "
    ".navbox, .toc, .gallery, .noprint"
)


@dataclass(frozen=True)
class TextBlock:
    """A cleaned paragraph or list item and its nearest section heading."""

    section_title: str
    text: str


def normalize_space(text: str) -> str:
    """Collapse display whitespace while retaining readable Unicode text."""
    return SPACE_RE.sub(" ", text).strip()


def normalized_words(text: str) -> list[str]:
    """Return lowercase word tokens used for sizing and deduplication."""
    return [match.group(0).casefold() for match in WORD_RE.finditer(text)]


def extract_blocks(html: str) -> list[TextBlock]:
    """Extract useful headings, paragraphs, and list items from article HTML."""
    soup = BeautifulSoup(html, "html.parser")
    for unwanted in soup.select(REMOVE_SELECTORS):
        unwanted.decompose()

    content = soup.select_one(".mw-parser-output") or soup
    current_section = "Introduction"
    blocks: list[TextBlock] = []

    for element in content.find_all(["h2", "h3", "h4", "p", "li"]):
        if not isinstance(element, Tag):
            continue
        # Navigation tables and infoboxes contain repeated site-wide text.
        if element.find_parent("table") is not None:
            continue

        text = normalize_space(element.get_text(" ", strip=True))
        if not text:
            continue
        if element.name in {"h2", "h3", "h4"}:
            current_section = text.removesuffix("[edit]").strip()
            continue
        if current_section.casefold() in SKIP_SECTIONS:
            continue
        # Ignore nested list parents because their child items are processed
        # separately and would otherwise duplicate the same words.
        if element.name == "li" and element.find(["ul", "ol"], recursive=False):
            continue
        if len(normalized_words(text)) >= 3:
            blocks.append(TextBlock(current_section, text))

    return blocks


def split_oversized_block(text: str, max_words: int) -> list[str]:
    """Split an exceptional oversized paragraph into bounded token windows."""
    matches = list(WORD_RE.finditer(text))
    if len(matches) <= max_words:
        return [text]
    pieces = []
    for start in range(0, len(matches), max_words):
        window = matches[start : start + max_words]
        pieces.append(text[window[0].start() : window[-1].end()])
    return pieces


def trailing_words(text: str, count: int) -> str:
    """Return a suffix containing at most ``count`` lexical tokens."""
    matches = list(WORD_RE.finditer(text))
    if not matches:
        return ""
    return text[matches[max(0, len(matches) - count)].start() :].strip()


def chunk_section(
    paragraphs: list[str],
    target_words: int,
    max_words: int,
    overlap_words: int,
) -> Iterator[str]:
    """Combine paragraphs into chunks while preserving their boundaries."""
    # Reserve room for overlap so a split paragraph plus its inherited suffix
    # still obeys the complete chunk maximum.
    paragraph_limit = max_words - overlap_words
    expanded = [
        piece
        for paragraph in paragraphs
        for piece in split_oversized_block(paragraph, paragraph_limit)
    ]
    current: list[str] = []
    current_count = 0

    for paragraph in expanded:
        paragraph_count = len(normalized_words(paragraph))
        if current and current_count + paragraph_count > max_words:
            completed = "\n\n".join(current)
            yield completed
            overlap = trailing_words(completed, overlap_words)
            current = [overlap, paragraph] if overlap else [paragraph]
            current_count = len(normalized_words(overlap)) + paragraph_count
        else:
            current.append(paragraph)
            current_count += paragraph_count

        if current_count >= target_words:
            completed = "\n\n".join(current)
            yield completed
            overlap = trailing_words(completed, overlap_words)
            current = [overlap] if overlap else []
            current_count = len(normalized_words(overlap))

    # Do not discard a short final fragment; merge behavior across section
    # boundaries would erase section provenance. The caller applies min size.
    if current and current_count > overlap_words:
        yield "\n\n".join(current)


def build_document_chunks(
    document: dict[str, Any],
    target_words: int,
    max_words: int,
    overlap_words: int,
    min_words: int,
) -> Iterator[dict[str, Any]]:
    """Turn one raw document into provenance-rich section chunks."""
    by_section: dict[str, list[str]] = defaultdict(list)
    for block in extract_blocks(document["html"]):
        by_section[block.section_title].append(block.text)

    chunk_index = 0
    for section_title, paragraphs in by_section.items():
        for body in chunk_section(paragraphs, target_words, max_words, overlap_words):
            if len(normalized_words(body)) < min_words:
                continue
            display_text = f"{document['title']} — {section_title}\n\n{body}"
            yield {
                "text": display_text,
                "dedup_text": body,
                "source_date": document["source_date"],
                "source_url": document["source_url"],
                "source_title": document["title"],
                "section_title": section_title,
                "chunk_index": chunk_index,
            }
            chunk_index += 1


class NearDuplicateFilter:
    """Remove exact and near duplicates using word-shingle Jaccard similarity."""

    def __init__(self, threshold: float = 0.90, shingle_size: int = 5) -> None:
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.hashes: set[str] = set()
        self.shingle_sets: list[set[str]] = []
        self.inverted_index: dict[str, set[int]] = defaultdict(set)

    def _shingles(self, text: str) -> set[str]:
        words = normalized_words(text)
        if len(words) < self.shingle_size:
            return {" ".join(words)}
        return {
            " ".join(words[index : index + self.shingle_size])
            for index in range(len(words) - self.shingle_size + 1)
        }

    def accept(self, text: str) -> tuple[bool, str]:
        """Return acceptance and the canonical SHA-256 content hash."""
        canonical = " ".join(normalized_words(text))
        content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if content_hash in self.hashes:
            return False, content_hash

        shingles = self._shingles(text)
        shared_counts: Counter[int] = Counter()
        for shingle in shingles:
            shared_counts.update(self.inverted_index.get(shingle, ()))

        for candidate_id, shared in shared_counts.items():
            candidate = self.shingle_sets[candidate_id]
            union_size = len(shingles) + len(candidate) - shared
            if union_size and shared / union_size >= self.threshold:
                return False, content_hash

        new_id = len(self.shingle_sets)
        self.shingle_sets.append(shingles)
        for shingle in shingles:
            self.inverted_index[shingle].add(new_id)
        self.hashes.add(content_hash)
        return True, content_hash


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Read JSONL with line-numbered errors suitable for data debugging."""
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from error


def validate_settings(args: argparse.Namespace) -> None:
    """Reject chunk settings that violate the guide or algorithm assumptions."""
    if not 20 <= args.overlap_words <= 50:
        raise SystemExit("--overlap-words must be within the guide's 20–50 range")
    if not 0 < args.min_words < args.target_words <= args.max_words:
        raise SystemExit("require 0 < min_words < target_words <= max_words")
    if args.max_words <= args.overlap_words:
        raise SystemExit("--max-words must be greater than --overlap-words")


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/resident_evil_requiem_chunks.jsonl"),
    )
    parser.add_argument("--corpus-start", type=date.fromisoformat, default=date(2023, 4, 1))
    parser.add_argument("--target-words", type=int, default=250)
    parser.add_argument("--max-words", type=int, default=350)
    parser.add_argument("--min-words", type=int, default=40)
    parser.add_argument("--overlap-words", type=int, default=35)
    parser.add_argument("--dedup-threshold", type=float, default=0.90)
    return parser.parse_args()


def main() -> None:
    """Preprocess raw documents and report auditable filtering counts."""
    args = parse_args()
    validate_settings(args)
    if not 0 < args.dedup_threshold <= 1:
        raise SystemExit("--dedup-threshold must be in (0, 1]")

    counts: Counter[str] = Counter()
    deduplicator = NearDuplicateFilter(args.dedup_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as output_file:
        for document in read_jsonl(args.input):
            counts["documents_read"] += 1
            if date.fromisoformat(document["source_date"]) < args.corpus_start:
                counts["documents_before_cutoff"] += 1
                continue
            for chunk in build_document_chunks(
                document,
                args.target_words,
                args.max_words,
                args.overlap_words,
                args.min_words,
            ):
                counts["chunks_created"] += 1
                accepted, content_hash = deduplicator.accept(chunk.pop("dedup_text"))
                if not accepted:
                    counts["chunks_deduplicated"] += 1
                    continue
                chunk["content_hash"] = content_hash
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                counts["chunks_written"] += 1

    print(json.dumps(dict(counts), indent=2))
    print(f"Processed chunks saved to {args.output}")


if __name__ == "__main__":
    main()
