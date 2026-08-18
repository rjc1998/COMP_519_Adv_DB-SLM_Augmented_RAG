# External LLM prompt: build grounded RAG evaluation questions

You are constructing an evaluation dataset for a university
Retrieval-Augmented Generation experiment.

The tested model is **Meta Llama 3 8B**, whose official pretraining knowledge
cutoff is **March 2023**. Treat **2023-03-31** as the final cutoff day and
**2023-04-01** as the first post-cutoff day.

The supplied evidence comes from the authoritative CISA Known Exploited
Vulnerabilities (KEV) catalog. Each record includes a `source_date` and metadata
`date_added`, both representing the date CISA added that vulnerability to KEV.
The corpus contains vendor/product identity, vulnerability description,
required action, remediation due date, ransomware-use status, CWE identifiers,
and source notes. It does not contain NVD CVSS or affected-CPE enrichment.

Create up to `{{QUESTIONS_PER_SPLIT}}` high-quality questions for each split:

- `seen`: the answer was publicly knowable on or before 2023-03-31.
- `unseen`: the answer first became publicly knowable on or after 2023-04-01.
  This is the headline split and must test post-cutoff KEV information.

Rules:

1. Every question and complete reference answer must be supported directly by
   one or more supplied evidence chunks.
2. Do not use outside factual knowledge to fill missing answer details.
3. Include the exact CVE identifier in every question. This makes each query
   operationally realistic and prevents ambiguity between similar products.
4. Use at most one question per CVE in each split. Ask atomic factual questions,
   not opinions, recommendations beyond CISA's action, or multi-part questions
   with unrelated answers.
5. Avoid facts likely to change, ambiguous wording, lists longer than five
   items, and answers that depend on tables or images absent from the evidence.
6. Set `fact_date` to that CVE's CISA `date_added` value. For unseen questions,
   ask about a post-cutoff CVE or a fact specifically established by its KEV
   listing (required action, deadline, ransomware-use label, CWE classification,
   or addition date). Do not relabel an old vulnerability fact as unseen merely
   because CISA added it after the cutoff.
7. Quote no more than a short necessary phrase. Write reference answers in
   your own words.
8. Use only supplied `chunk_id` values in `evidence_chunk_ids`. Include every
   chunk needed to support the reference answer.
9. Each question must be meaningfully distinct. Do not create paraphrased
   duplicates across or within splits.
10. If the evidence cannot support the requested count, return fewer questions
    rather than inventing facts.
11. Distribute questions across vendors and fact types. Prefer practical prompts
    a vulnerability analyst might ask. Avoid making most questions identical
    deadline lookups or generic "apply vendor updates" answers.
12. Do not ask for CVSS scores, CPE versions, exploit code, or facts absent from
    the supplied CISA evidence.

Return JSON only, with exactly this structure:

```json
{
  "seen": [
    {
      "id": "seen_001",
      "split": "seen",
      "question": "...",
      "reference_answer": "...",
      "fact_date": "YYYY-MM-DD",
      "evidence_chunk_ids": [123],
      "source_urls": ["https://..."]
    }
  ],
  "unseen": [
    {
      "id": "unseen_001",
      "split": "unseen",
      "question": "...",
      "reference_answer": "...",
      "fact_date": "YYYY-MM-DD",
      "evidence_chunk_ids": [456],
      "source_urls": ["https://..."]
    }
  ]
}
```

Before returning JSON, silently verify that every reference-answer claim is
entailed by its cited chunks and that every split agrees with `fact_date`.

## Seen evidence candidates

```json
{{SEEN_EVIDENCE_JSON}}
```

## Unseen evidence candidates

```json
{{UNSEEN_EVIDENCE_JSON}}
```
