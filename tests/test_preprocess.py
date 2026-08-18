"""Tests for deterministic CISA/NVD preprocessing behavior."""
from __future__ import annotations
import unittest
from ingest.preprocess import NearDuplicateFilter, build_document_chunks, chunk_section, cpe_criteria, metric_summary, normalized_words, split_oversized_block, structured_sections


def sample_document() -> dict:
    """Return a compact joined record with each supported metadata family."""
    return {"corpus_key":"cisa_kev","external_id":"CVE-2024-0001","source_date":"2024-01-10","source_url":"https://nvd.nist.gov/vuln/detail/CVE-2024-0001","source_title":"CVE-2024-0001 — Example Gateway",
        "kev":{"cveID":"CVE-2024-0001","vendorProject":"Example","product":"Gateway","vulnerabilityName":"Example Remote Code Execution Vulnerability","dateAdded":"2024-01-10","shortDescription":"The gateway permits remote code execution through crafted input.","requiredAction":"Apply vendor mitigations.","dueDate":"2024-01-31","knownRansomwareCampaignUse":"Known","notes":"Review exposed systems.","cwes":["CWE-20"]},
        "nvd":{"published":"2024-01-01T00:00:00.000","lastModified":"2024-01-11T00:00:00.000","descriptions":[{"lang":"en","value":"Improper input validation permits code execution."}],"metrics":{"cvssMetricV31":[{"cvssData":{"version":"3.1","baseScore":9.8,"baseSeverity":"CRITICAL","vectorString":"CVSS:3.1/AV:N/AC:L"}}]},"weaknesses":[{"description":[{"lang":"en","value":"CWE-20"}]}],"configurations":[{"nodes":[{"cpeMatch":[{"criteria":"cpe:2.3:a:example:gateway:*:*:*:*:*:*:*:*"}]}]}],"references":[{"url":"https://example.com/advisory"}]}}


class StructuredSectionTests(unittest.TestCase):
    def test_preserves_security_fields_and_provenance(self) -> None:
        sections=structured_sections(sample_document()); joined=" ".join(x for values in sections.values() for x in values)
        self.assertIn("Apply vendor mitigations",joined); self.assertIn("base score 9.8",joined); self.assertIn("CWE-20",joined); self.assertIn("cpe:2.3:a:example",joined)

    def test_chunks_include_corpus_id_metadata_and_unseen_era(self) -> None:
        chunks=list(build_document_chunks(sample_document(),80,150,25,10))
        self.assertGreaterEqual(len(chunks),2); self.assertTrue(all(c["external_id"]=="CVE-2024-0001" for c in chunks)); self.assertTrue(all(c["metadata"]["era"]=="unseen" for c in chunks))
        self.assertIn("CWE-20",chunks[0]["metadata"]["cwes"])

    def test_helpers_tolerate_missing_nvd(self) -> None:
        self.assertEqual(metric_summary(None),[]); self.assertEqual(cpe_criteria(None),[])


class ChunkTests(unittest.TestCase):
    def test_overlap_is_carried_between_chunks(self) -> None:
        paragraphs=[" ".join(f"first{i}" for i in range(40))," ".join(f"second{i}" for i in range(40))]
        chunks=list(chunk_section(paragraphs,40,60,20)); self.assertEqual(len(chunks),2); self.assertTrue(chunks[1].startswith("first20 first21"))

    def test_punctuation_delimited_tokens_obey_maximum(self) -> None:
        pieces=split_oversized_block(",".join(f"token{i}" for i in range(500)),220)
        self.assertEqual([len(normalized_words(piece)) for piece in pieces],[220,220,60])

    def test_exact_and_near_duplicates_are_rejected(self) -> None:
        dedup=NearDuplicateFilter(.75,2); original="alpha beta gamma delta epsilon zeta eta theta"
        self.assertTrue(dedup.accept(original)[0]); self.assertFalse(dedup.accept(original)[0]); self.assertFalse(dedup.accept("alpha beta gamma delta epsilon zeta eta iota")[0])


if __name__=="__main__": unittest.main()
