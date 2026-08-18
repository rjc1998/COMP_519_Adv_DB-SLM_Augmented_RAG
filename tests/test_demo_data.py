"""Tests for the safe static-demo data export."""
import json
from pathlib import Path
from demo.build_demo_data import build_demo_payload

def test_build_demo_payload_uses_fixed_k_three(tmp_path:Path)->None:
    questions=tmp_path/"q.json"; responses=tmp_path/"r.jsonl"
    questions.write_text(json.dumps({"unseen":[{"id":"unseen_001","question":"Q?","reference_answer":"A","fact_date":"2026-01-01","source_urls":[]}]}),encoding="utf-8")
    rows=[{"response_id":"unseen_001_baseline","answer":"UNKNOWN","generation_seconds":1.0}]
    rows += [{"response_id":"unseen_001_rag_k3","answer":"A","generation_seconds":2.0,"retrieved_chunks":[]}]
    responses.write_text("\n".join(json.dumps(row) for row in rows),encoding="utf-8")
    payload=build_demo_payload(questions,responses)
    assert payload[0]["baseline"]["answer"]=="UNKNOWN"
    assert payload[0]["rag"]["answer"]=="A"
