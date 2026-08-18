# External LLM prompt: build grounded RAG evaluation questions

You are constructing an evaluation dataset for a university
Retrieval-Augmented Generation experiment.

The tested model is **Meta Llama 3 8B**, whose official pretraining knowledge
cutoff is **March 2023**. Treat **2023-03-31** as the final cutoff day and
**2023-04-01** as the first post-cutoff day.

The supplied evidence comes from a curated Resident Evil Fandom corpus. Every
document revision is post-cutoff, but the facts described inside a revision may
be older. Classify questions by the date the underlying fact first became
publicly knowable—not by the wiki revision date.

Create up to `{{QUESTIONS_PER_SPLIT}}` high-quality questions for each split:

- `seen`: the answer was publicly knowable on or before 2023-03-31.
- `unseen`: the answer first became publicly knowable on or after 2023-04-01.
  Prefer Resident Evil Requiem facts for this headline split.

Rules:

1. Every question and complete reference answer must be supported directly by
   one or more supplied evidence chunks.
2. Do not use outside factual knowledge to fill missing answer details.
3. Questions must name their subject clearly. Avoid under-specified prompts
   such as "What is the ninth game called?"
4. Ask atomic factual questions, not opinions, trivia requiring inference, or
   multi-part questions with unrelated answers.
5. Avoid facts likely to change, ambiguous wording, lists longer than five
   items, and answers that depend on tables or images absent from the evidence.
6. `fact_date` must be the real-world date when the fact became public. Use
   `YYYY-MM-DD`. If that date cannot be established confidently from the
   evidence, do not create the question.
7. Quote no more than a short necessary phrase. Write reference answers in
   your own words.
8. Use only supplied `chunk_id` values in `evidence_chunk_ids`. Include every
   chunk needed to support the reference answer.
9. Each question must be meaningfully distinct. Do not create paraphrased
   duplicates across or within splits.
10. If the evidence cannot support the requested count, return fewer questions
    rather than inventing facts.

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

