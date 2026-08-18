"""Download a focused Resident Evil Requiem corpus from Fandom.

The downloader starts from the wiki's curated ``Resident Evil Requiem``
category and recursively follows subcategories. This is intentionally stricter
than accepting pages that merely contain words such as "Resident Evil 9".

Raw documents are written as JSON Lines so preprocessing can be repeated
without downloading the wiki again. Rendered article HTML and revision
metadata both come from the public MediaWiki API; the preprocessor extracts
only meaningful headings and paragraphs from that HTML.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterator
from datetime import date, datetime
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://residentevil.fandom.com/api.php"
ROOT_CATEGORY = "Category:Resident Evil Requiem"
USER_AGENT = "COMP519-Requiem-RAG/1.0 (educational research project)"

LOGGER = logging.getLogger(__name__)


class MediaWikiClient:
    """Small, dependency-free client for the MediaWiki Action API."""

    def __init__(
        self,
        api_url: str = API_URL,
        request_delay: float = 0.25,
        max_retries: int = 3,
    ) -> None:
        self.api_url = api_url
        self.request_delay = request_delay
        self.max_retries = max_retries

    def request(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Make one API request, retrying transient network/server failures."""
        query = urlencode({"format": "json", "formatversion": 2, **parameters})
        request = Request(f"{self.api_url}?{query}", headers={"User-Agent": USER_AGENT})

        for attempt in range(1, self.max_retries + 1):
            try:
                with urlopen(request, timeout=30) as response:  # noqa: S310 - fixed HTTPS API
                    result = json.load(response)
                if "error" in result:
                    raise RuntimeError(f"MediaWiki API error: {result['error']}")
                time.sleep(self.request_delay)
                return result
            except (HTTPError, URLError, TimeoutError) as error:
                if attempt == self.max_retries:
                    raise RuntimeError("MediaWiki request failed after retries") from error
                wait_seconds = 2 ** (attempt - 1)
                LOGGER.warning("Request failed; retrying in %s second(s)", wait_seconds)
                time.sleep(wait_seconds)

        raise AssertionError("Retry loop exited unexpectedly")

    def paginated(self, parameters: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield every result page while following MediaWiki continuation tokens."""
        continuation: dict[str, Any] = {}
        while True:
            response = self.request({**parameters, **continuation})
            yield response
            continuation = response.get("continue", {})
            if not continuation:
                return


def collect_category_pages(
    client: MediaWikiClient,
    root_category: str,
    max_category_depth: int,
) -> tuple[set[int], set[str]]:
    """Return main-namespace page IDs found through recursive categories.

    Category membership is the project's topic-relevance filter. Only article
    pages (namespace 0) are retained; category pages are traversed but are not
    themselves treated as corpus documents.
    """
    page_ids: set[int] = set()
    visited_categories: set[str] = set()
    pending: list[tuple[str, int]] = [(root_category, 0)]

    while pending:
        category, depth = pending.pop()
        if category in visited_categories:
            continue
        visited_categories.add(category)
        LOGGER.info("Scanning %s (depth %d)", category, depth)

        for response in client.paginated(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category,
                "cmtype": "page|subcat",
                "cmlimit": "max",
            }
        ):
            for member in response["query"]["categorymembers"]:
                namespace = member["ns"]
                if namespace == 0:
                    page_ids.add(member["pageid"])
                elif namespace == 14 and depth < max_category_depth:
                    pending.append((member["title"], depth + 1))

    return page_ids, visited_categories


def batched(values: list[int], size: int = 20) -> Iterator[list[int]]:
    """Yield fixed-size batches without requiring a third-party utility."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


def fetch_documents(
    client: MediaWikiClient,
    page_ids: set[int],
    cutoff_date: date,
    root_categories: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield parsed pages whose latest revision is after ``cutoff_date``."""
    for page_id_batch in batched(sorted(page_ids)):
        response = client.request(
            {
                "action": "query",
                "pageids": "|".join(str(page_id) for page_id in page_id_batch),
                "prop": "info|revisions",
                "inprop": "url",
                "rvprop": "ids|timestamp",
            }
        )
        for page in response["query"]["pages"]:
            revisions = page.get("revisions", [])
            if not revisions:
                continue

            revision = revisions[0]
            revision_time = datetime.fromisoformat(
                revision["timestamp"].replace("Z", "+00:00")
            )
            if revision_time.date() <= cutoff_date:
                continue

            # Fandom does not enable MediaWiki's optional TextExtracts API on
            # this wiki. The core parse API is therefore used to obtain the
            # rendered content and its authoritative section structure.
            parsed = client.request(
                {
                    "action": "parse",
                    "oldid": revision["revid"],
                    "prop": "text|sections|revid",
                }
            )["parse"]

            yield {
                "page_id": page["pageid"],
                "revision_id": revision["revid"],
                "title": page["title"],
                "source_url": page["fullurl"],
                "source_date": revision_time.date().isoformat(),
                "revision_timestamp": revision_time.isoformat(),
                "root_categories": root_categories or [ROOT_CATEGORY],
                "sections": parsed.get("sections", []),
                "html": parsed["text"],
            }


def parse_iso_date(value: str) -> date:
    """Parse a command-line ISO date and produce a helpful validation error."""
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a date in YYYY-MM-DD format") from error


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root-category",
        action="append",
        dest="root_categories",
        help=(
            "Category root to crawl; repeat for multiple roots. "
            f"Default: {ROOT_CATEGORY!r}."
        ),
    )
    parser.add_argument(
        "--cutoff-date",
        required=True,
        type=parse_iso_date,
        help="Exclude pages whose latest revision is on/before this date.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/resident_evil_requiem.jsonl"),
        help="Destination JSONL file.",
    )
    parser.add_argument(
        "--max-category-depth",
        type=int,
        default=4,
        help="Maximum nested category depth to traverse (default: 4).",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.25,
        help="Polite delay in seconds after successful API requests.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        help="Optional pilot-run limit; omit for the full discovered corpus.",
    )
    return parser.parse_args()


def main() -> None:
    """Discover, filter, and save the raw corpus."""
    args = parse_args()
    if args.max_category_depth < 0:
        raise SystemExit("--max-category-depth must be non-negative")
    if args.request_delay < 0:
        raise SystemExit("--request-delay must be non-negative")
    if args.max_documents is not None and args.max_documents <= 0:
        raise SystemExit("--max-documents must be positive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    client = MediaWikiClient(request_delay=args.request_delay)
    root_categories = args.root_categories or [ROOT_CATEGORY]
    page_ids: set[int] = set()
    categories: set[str] = set()
    for root_category in root_categories:
        root_page_ids, root_visited = collect_category_pages(
            client, root_category, args.max_category_depth
        )
        page_ids.update(root_page_ids)
        categories.update(root_visited)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    document_count = 0
    documents = fetch_documents(client, page_ids, args.cutoff_date, root_categories)
    if args.max_documents is not None:
        documents = islice(documents, args.max_documents)
    with args.output.open("w", encoding="utf-8") as output_file:
        for document in documents:
            output_file.write(json.dumps(document, ensure_ascii=False) + "\n")
            document_count += 1

    LOGGER.info(
        "Saved %d documents from %d categories (%d candidate pages) to %s",
        document_count,
        len(categories),
        len(page_ids),
        args.output,
    )


if __name__ == "__main__":
    main()
