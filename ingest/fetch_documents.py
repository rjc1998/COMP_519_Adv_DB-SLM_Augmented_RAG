"""Fetch CISA KEV records and enrich them with NVD CVE 2.0 data.

CISA defines the corpus: only vulnerabilities in the authoritative Known
Exploited Vulnerabilities catalog are retained. Each record is optionally
enriched from NVD and cached independently, making long rate-limited downloads
safe to resume. No database writes occur in this stage.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
CISA_CATALOG_URL = "https://www.cisa.gov/known-exploited-vulnerabilities-catalog"
NVD_CVE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
USER_AGENT = "COMP519-KEV-RAG/2.0 educational research"
CUTOFF = date(2023, 3, 31)
REQUIRED_KEV_FIELDS = {
    "cveID", "vendorProject", "product", "vulnerabilityName", "dateAdded",
    "shortDescription", "requiredAction", "dueDate", "knownRansomwareCampaignUse",
}


def request_json(url: str, headers: dict[str, str] | None = None, retries: int = 4) -> dict[str, Any]:
    """Download JSON with bounded exponential backoff for transient failures."""
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    request_headers.update(headers or {})
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=request_headers), timeout=60) as response:  # noqa: S310
                return json.load(response)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed to download {url}: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("retry loop must return or raise")


def validate_kev_catalog(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return KEV entries after validating the catalog's required fields."""
    vulnerabilities = payload.get("vulnerabilities")
    if not isinstance(vulnerabilities, list):
        raise ValueError("CISA payload does not contain a vulnerabilities list")
    for index, record in enumerate(vulnerabilities):
        missing = REQUIRED_KEV_FIELDS - record.keys()
        if missing:
            raise ValueError(f"CISA record {index} is missing {sorted(missing)}")
        date.fromisoformat(record["dateAdded"])
        date.fromisoformat(record["dueDate"])
    return vulnerabilities


def select_records(records: list[dict[str, Any]], limit: int | None, balanced: bool) -> list[dict[str, Any]]:
    """Select a deterministic full or cutoff-balanced pilot collection."""
    ordered = sorted(records, key=lambda row: (row["dateAdded"], row["cveID"]), reverse=True)
    if limit is None:
        return ordered
    if not balanced:
        return ordered[:limit]
    post = [row for row in ordered if date.fromisoformat(row["dateAdded"]) > CUTOFF]
    seen = [row for row in ordered if date.fromisoformat(row["dateAdded"]) <= CUTOFF]
    post_count = (limit + 1) // 2
    selected = post[:post_count] + seen[: limit - post_count]
    return sorted(selected, key=lambda row: (row["dateAdded"], row["cveID"]), reverse=True)


def fetch_nvd(cve_id: str, api_key: str | None) -> dict[str, Any] | None:
    """Fetch one NVD vulnerability, returning None when NVD has no record."""
    url = f"{NVD_CVE_URL}?{urlencode({'cveId': cve_id})}"
    headers = {"apiKey": api_key} if api_key else {}
    payload = request_json(url, headers=headers)
    vulnerabilities = payload.get("vulnerabilities", [])
    return vulnerabilities[0].get("cve") if vulnerabilities else None


def cached_nvd(cve_id: str, cache_dir: Path, api_key: str | None, delay: float) -> dict[str, Any] | None:
    """Read an enrichment cache entry or fetch and atomically persist it."""
    cache_path = cache_dir / f"{cve_id}.json"
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload.get("nvd")
    nvd = fetch_nvd(cve_id, api_key)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"cve_id": cve_id, "nvd": nvd}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache_path)
    if delay:
        time.sleep(delay)
    return nvd


def parse_args() -> argparse.Namespace:
    """Parse ingestion options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/kev_documents.jsonl"))
    parser.add_argument("--cisa-cache", type=Path, default=Path("data/raw/cisa_kev_catalog.json"))
    parser.add_argument("--nvd-cache-dir", type=Path, default=Path("data/raw/nvd_cache"))
    parser.add_argument("--limit", type=int, help="Pilot record limit; omit for the full catalog.")
    parser.add_argument("--balanced", action="store_true", help="Split a limited pilot across both cutoff eras.")
    parser.add_argument("--refresh-cisa", action="store_true")
    parser.add_argument("--skip-nvd", action="store_true")
    parser.add_argument("--nvd-api-key", default=os.getenv("NVD_API_KEY"))
    parser.add_argument("--delay", type=float, help="Seconds between uncached NVD calls.")
    return parser.parse_args()


def main() -> None:
    """Build raw, provenance-rich JSONL without touching PostgreSQL."""
    load_dotenv()
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.delay is not None and args.delay < 0:
        raise SystemExit("--delay cannot be negative")

    if args.cisa_cache.exists() and not args.refresh_cisa:
        catalog = json.loads(args.cisa_cache.read_text(encoding="utf-8"))
    else:
        catalog = request_json(CISA_KEV_URL)
        args.cisa_cache.parent.mkdir(parents=True, exist_ok=True)
        args.cisa_cache.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    records = select_records(validate_kev_catalog(catalog), args.limit, args.balanced)
    delay = args.delay if args.delay is not None else (0.7 if args.nvd_api_key else 6.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    enriched = missing = 0
    with args.output.open("w", encoding="utf-8") as output_file:
        for index, kev in enumerate(records, start=1):
            nvd = None if args.skip_nvd else cached_nvd(kev["cveID"], args.nvd_cache_dir, args.nvd_api_key, delay)
            enriched += nvd is not None
            missing += nvd is None
            output_file.write(json.dumps({
                "corpus_key": "cisa_kev",
                "external_id": kev["cveID"],
                "source_date": kev["dateAdded"],
                "source_url": CISA_CATALOG_URL,
                "source_title": f"{kev['cveID']} — {kev['vendorProject']} {kev['product']}",
                "cisa_catalog_version": catalog.get("catalogVersion"),
                "cisa_date_released": catalog.get("dateReleased"),
                "kev": kev,
                "nvd": nvd,
            }, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(records)}] {kev['cveID']}", flush=True)
    print(json.dumps({"records": len(records), "nvd_enriched": enriched, "nvd_missing": missing}, indent=2))
    print(f"Raw documents saved to {args.output}")


if __name__ == "__main__":
    main()
