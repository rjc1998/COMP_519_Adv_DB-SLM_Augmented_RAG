"""Convert CISA KEV and NVD records into focused, auditable text chunks."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b[\w'.:/-]+\b", flags=re.UNICODE)
CUTOFF = date(2023, 3, 31)


def normalize_space(text: str) -> str:
    """Collapse source formatting into stable display text."""
    return SPACE_RE.sub(" ", str(text)).strip()


def normalized_words(text: str) -> list[str]:
    """Return lowercase lexical tokens for sizing and deduplication."""
    return [match.group(0).casefold() for match in WORD_RE.finditer(text)]


def split_oversized_block(text: str, max_words: int) -> list[str]:
    """Split a long structured field into bounded lexical windows."""
    matches = list(WORD_RE.finditer(text))
    if len(matches) <= max_words:
        return [text]
    return [
        text[window[0].start():window[-1].end()]
        for start in range(0, len(matches), max_words)
        if (window := matches[start:start + max_words])
    ]


def trailing_words(text: str, count: int) -> str:
    """Return a suffix containing no more than count lexical tokens."""
    matches = list(WORD_RE.finditer(text))
    return text[matches[max(0, len(matches) - count)].start():].strip() if matches else ""


def chunk_section(paragraphs: list[str], target_words: int, max_words: int, overlap_words: int) -> Iterator[str]:
    """Combine structured paragraphs while respecting limits and overlap."""
    expanded = [piece for paragraph in paragraphs for piece in split_oversized_block(paragraph, max_words - overlap_words)]
    current: list[str] = []
    count = 0
    has_new_content = False
    for paragraph in expanded:
        paragraph_count = len(normalized_words(paragraph))
        if current and count + paragraph_count > max_words:
            completed = "\n\n".join(current)
            yield completed
            overlap = trailing_words(completed, overlap_words)
            current = [overlap, paragraph] if overlap else [paragraph]
            count = len(normalized_words(overlap)) + paragraph_count
            has_new_content = True
        else:
            current.append(paragraph)
            count += paragraph_count
            has_new_content = True
        if count >= target_words:
            completed = "\n\n".join(current)
            yield completed
            overlap = trailing_words(completed, overlap_words)
            current = [overlap] if overlap else []
            count = len(normalized_words(overlap))
            has_new_content = False
    if current and has_new_content:
        yield "\n\n".join(current)


def english_description(nvd: dict[str, Any] | None) -> str | None:
    """Select NVD's English CVE description when available."""
    for item in (nvd or {}).get("descriptions", []):
        if item.get("lang") == "en" and item.get("value"):
            return normalize_space(item["value"])
    return None


def metric_summary(nvd: dict[str, Any] | None) -> list[str]:
    """Flatten available CVSS metrics without assuming one schema version."""
    summaries = []
    metrics = (nvd or {}).get("metrics", {})
    for family in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        for metric in metrics.get(family, []):
            data = metric.get("cvssData", {})
            parts = [f"CVSS version {data.get('version', 'unknown')}"]
            if data.get("baseScore") is not None:
                parts.append(f"base score {data['baseScore']}")
            if data.get("baseSeverity") or metric.get("baseSeverity"):
                parts.append(f"severity {data.get('baseSeverity') or metric.get('baseSeverity')}")
            if data.get("vectorString"):
                parts.append(f"vector {data['vectorString']}")
            summaries.append(", ".join(parts) + ".")
    return summaries


def weaknesses(nvd: dict[str, Any] | None) -> list[str]:
    """Extract distinct English CWE identifiers and descriptions."""
    values = []
    for weakness in (nvd or {}).get("weaknesses", []):
        for item in weakness.get("description", []):
            value = normalize_space(item.get("value", ""))
            if item.get("lang") == "en" and value and value not in values:
                values.append(value)
    return values


def cpe_criteria(nvd: dict[str, Any] | None) -> list[str]:
    """Recursively extract unique affected CPE match criteria."""
    found: list[str] = []
    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for match in node.get("cpeMatch", []):
                criteria = match.get("criteria")
                if criteria and criteria not in found:
                    found.append(criteria)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)
    visit((nvd or {}).get("configurations", []))
    return found


def reference_urls(nvd: dict[str, Any] | None) -> list[str]:
    """Return distinct NVD reference URLs in source order."""
    return list(dict.fromkeys(item["url"] for item in (nvd or {}).get("references", []) if item.get("url")))


def structured_sections(document: dict[str, Any]) -> dict[str, list[str]]:
    """Create human-readable sections from one joined KEV/NVD record."""
    kev, nvd = document["kev"], document.get("nvd")
    sections: dict[str, list[str]] = {
        "CISA vulnerability profile": [
            f"{kev['cveID']} affects {kev['vendorProject']} {kev['product']}. {kev['vulnerabilityName']}.",
            normalize_space(kev["shortDescription"]),
            f"CISA added this vulnerability to the Known Exploited Vulnerabilities catalog on {kev['dateAdded']}.",
        ],
        "CISA required response": [
            f"Required action: {normalize_space(kev['requiredAction'])}",
            f"Remediation due date: {kev['dueDate']}.",
            f"Known use in ransomware campaigns: {kev['knownRansomwareCampaignUse']}.",
        ],
    }
    kev_cwes = [normalize_space(value) for value in kev.get("cwes", []) if normalize_space(value)]
    if kev_cwes:
        sections["CISA vulnerability profile"].append(
            f"CISA weakness classifications: {', '.join(kev_cwes)}."
        )
    if kev.get("notes"):
        sections["CISA required response"].append(f"CISA notes: {normalize_space(kev['notes'])}")
    description = english_description(nvd)
    technical = ([f"NVD description: {description}"] if description else []) + metric_summary(nvd)
    cwes = weaknesses(nvd)
    if cwes:
        technical.append(f"Weakness classifications: {', '.join(cwes)}.")
    if nvd:
        technical.append(f"NVD published: {nvd.get('published', 'unknown')}. Last modified: {nvd.get('lastModified', 'unknown')}.")
    cpes = cpe_criteria(nvd)
    if cpes:
        technical.extend(["Affected CPE criteria:", *cpes[:10]])
    refs = reference_urls(nvd)
    if refs:
        technical.extend(["Selected NVD reference URLs:", *refs[:6]])
    if technical:
        sections["NVD technical context"] = technical
    return sections


class NearDuplicateFilter:
    """Reject exact and high-overlap chunks using word-shingle Jaccard."""
    def __init__(self, threshold: float = .90, shingle_size: int = 5) -> None:
        self.threshold, self.shingle_size = threshold, shingle_size
        self.hashes: set[str] = set()
        self.shingle_sets: list[set[str]] = []
        self.index: dict[str, set[int]] = defaultdict(set)

    def accept(self, text: str) -> tuple[bool, str]:
        """Return whether text is unique and its stable SHA-256 hash."""
        canonical = " ".join(normalized_words(text))
        content_hash = hashlib.sha256(canonical.encode()).hexdigest()
        if content_hash in self.hashes:
            return False, content_hash
        words = normalized_words(text)
        shingles = {" ".join(words[i:i+self.shingle_size]) for i in range(max(1, len(words)-self.shingle_size+1))} or {canonical}
        candidates: Counter[int] = Counter()
        for shingle in shingles:
            candidates.update(self.index.get(shingle, ()))
        for candidate_id, shared in candidates.items():
            other = self.shingle_sets[candidate_id]
            if shared / (len(shingles) + len(other) - shared) >= self.threshold:
                return False, content_hash
        new_id = len(self.shingle_sets)
        self.shingle_sets.append(shingles)
        for shingle in shingles:
            self.index[shingle].add(new_id)
        self.hashes.add(content_hash)
        return True, content_hash


def build_document_chunks(document: dict[str, Any], target_words: int, max_words: int, overlap_words: int, min_words: int) -> Iterator[dict[str, Any]]:
    """Yield database-ready chunks for one vulnerability."""
    kev = document["kev"]
    metadata = {
        "cve_id": kev["cveID"], "vendor": kev["vendorProject"], "product": kev["product"],
        "date_added": kev["dateAdded"], "due_date": kev["dueDate"],
        "ransomware_use": kev["knownRansomwareCampaignUse"],
        "era": "unseen" if date.fromisoformat(kev["dateAdded"]) > CUTOFF else "seen",
        "nvd_enriched": document.get("nvd") is not None,
        "cwes": list(dict.fromkeys(kev.get("cwes", []) + weaknesses(document.get("nvd")))),
        "nvd_url": f"https://nvd.nist.gov/vuln/detail/{kev['cveID']}",
    }
    chunk_index = 0
    for section, paragraphs in structured_sections(document).items():
        for body in chunk_section(paragraphs, target_words, max_words, overlap_words):
            text = f"{document['source_title']} — {section}\n\n{body}"
            if len(normalized_words(text)) < min_words:
                continue
            source_url = metadata["nvd_url"] if section.startswith("NVD") else document["source_url"]
            yield {"corpus_key": document["corpus_key"], "external_id": document["external_id"],
                   "text": text, "dedup_text": text, "source_date": document["source_date"],
                   "source_url": source_url, "source_title": document["source_title"],
                   "section_title": section, "chunk_index": chunk_index, "metadata": metadata}
            chunk_index += 1


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Read JSONL with line-numbered validation errors."""
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try: yield json.loads(line)
                except json.JSONDecodeError as error: raise ValueError(f"Invalid JSON on {path}:{number}") from error


def parse_args() -> argparse.Namespace:
    """Parse preprocessing settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/cisa_kev_chunks.jsonl"))
    parser.add_argument("--target-words", type=int, default=130)
    parser.add_argument("--max-words", type=int, default=220)
    parser.add_argument("--min-words", type=int, default=18)
    parser.add_argument("--overlap-words", type=int, default=25)
    parser.add_argument("--dedup-threshold", type=float, default=.92)
    return parser.parse_args()


def main() -> None:
    """Preprocess all raw records and print auditable counts."""
    args = parse_args()
    if not 20 <= args.overlap_words <= 50 or not 0 < args.min_words < args.target_words <= args.max_words:
        raise SystemExit("require overlap 20–50 and 0 < min < target <= max")
    dedup, counts = NearDuplicateFilter(args.dedup_threshold), Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for document in read_jsonl(args.input):
            counts["documents_read"] += 1
            counts[f"documents_{'unseen' if date.fromisoformat(document['source_date']) > CUTOFF else 'seen'}"] += 1
            for chunk in build_document_chunks(document, args.target_words, args.max_words, args.overlap_words, args.min_words):
                counts["chunks_created"] += 1
                accepted, digest = dedup.accept(chunk.pop("dedup_text"))
                if not accepted:
                    counts["chunks_deduplicated"] += 1
                    continue
                chunk["content_hash"] = digest
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                counts["chunks_written"] += 1
    print(json.dumps(dict(counts), indent=2)); print(f"Processed chunks saved to {args.output}")


if __name__ == "__main__": main()
