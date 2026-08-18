"""Tests for deterministic KEV validation and pilot selection."""
from __future__ import annotations
import unittest
from ingest.fetch_documents import select_records, validate_kev_catalog


def record(cve:str,added:str)->dict:
    return {"cveID":cve,"vendorProject":"Vendor","product":"Product","vulnerabilityName":"Name","dateAdded":added,"shortDescription":"Description","requiredAction":"Patch","dueDate":"2026-12-01","knownRansomwareCampaignUse":"Unknown"}


class KevCatalogTests(unittest.TestCase):
    def test_validates_required_fields(self)->None:
        rows=validate_kev_catalog({"vulnerabilities":[record("CVE-2024-1","2024-01-01")]}); self.assertEqual(rows[0]["cveID"],"CVE-2024-1")

    def test_rejects_missing_required_fields(self)->None:
        with self.assertRaisesRegex(ValueError,"missing"): validate_kev_catalog({"vulnerabilities":[{"cveID":"CVE-1"}]})

    def test_balanced_pilot_spans_cutoff(self)->None:
        rows=[record("CVE-2024-1","2024-01-01"),record("CVE-2025-1","2025-01-01"),record("CVE-2022-1","2022-01-01"),record("CVE-2023-1","2023-03-01")]
        selected=select_records(rows,4,True); self.assertEqual(sum(row["dateAdded"]>"2023-03-31" for row in selected),2)


if __name__=="__main__": unittest.main()
