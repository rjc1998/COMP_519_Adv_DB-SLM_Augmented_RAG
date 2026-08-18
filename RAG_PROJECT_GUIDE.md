# RAG Database v2: Testing Knowledge Cutoff with a Focused, Post-Cutoff Corpus

## Project Goal

Build a Retrieval-Augmented Generation (RAG) pipeline that demonstrably improves an LLM's
answers on questions the LLM could not otherwise know, by using a **narrow, topically-focused
dataset published after the model's training cutoff**. This is a follow-up to a prior project where
the corpus was too broad and unfiltered, causing RAG improvements to plateau around k=3-5 and
to actually hurt performance on unseen questions.

**Core hypothesis to prove:** If the corpus is (a) topically focused and (b) strictly post-cutoff,
then RAG should produce a large, unambiguous improvement over baseline on "unseen" questions,
and the ideal k value should be higher than in the original project (since more neighbors will
actually be relevant).

---

## 1. Model Selection

Pick ONE local model with a clearly documented training cutoff. Confirm the cutoff date from the
official model card — do not assume.

Candidates (in order of preference, easiest first):
- **Llama 3 8B** (cutoff ~March 2023) — reuse existing Ollama setup from prior project
- **Mistral 7B v0.2/v0.3** — similarly old cutoff, lightweight
- **Phi-3-mini** — smaller/faster if compute-constrained

Action item: write a small script to sanity-check the cutoff by asking the model about known
events before and after the candidate cutoff date, to empirically confirm the boundary before
building the dataset around it.

---

## 2. Dataset Selection & Construction

### Requirements
- Single, narrow topic (NOT a broad multi-topic dump like last time)
- Content clearly dated **after** the model's cutoff
- Target roughly 4,000–5,000 authoritative chunks from CISA KEV and NVD
  (quality remains more important than padding the corpus)

### Candidate sources
- Wikipedia dump filtered to one category (e.g. a sports season, a single ongoing news topic,
  a specific product line), restricted to post-cutoff revisions/events
- News articles about a single company/product/franchise released after cutoff
- arXiv abstracts from one subfield, filtered to post-cutoff publication dates

### Preprocessing pipeline
1. Scrape/download raw source documents
2. Filter to confirm topic relevance (avoid the "keyword filter still lets unrelated docs through"
   mistake from last time — use stricter category/source filtering, not just keyword matching)
3. Filter to confirm post-cutoff dates only
4. Chunk by paragraph/section boundary (NOT fixed word count) with ~20–50 word overlap between
   chunks
5. Deduplicate near-identical chunks
6. Embed chunks with `sentence-transformers` (use `all-mpnet-base-v2` instead of MiniLM for
   better retrieval quality)
7. Normalize vectors and load into a `pgvector`-backed PostgreSQL table

---

## 3. Pipeline Architecture

```
User Question
     │
     ▼
Embed question (sentence-transformers)
     │
     ▼
Retrieve top-k chunks from pgvector (k-NN)
     │
     ├─── optional: BM25 / hybrid retrieval pass for comparison
     │
     ▼
Concatenate retrieved chunks into context
     │
     ▼
Prompt LLM: "Answer using the following context: {context}\n\nQuestion: {question}"
     │
     ▼
Generated Answer
```

### Components to build
- `db/schema.sql` — pgvector table schema (chunk_id, text, embedding, source_date, source_url)
- `ingest/preprocess.py` — cleans, filters, and chunks raw source documents
- `ingest/embed_and_load.py` — embeds chunks and inserts into pgvector
- `pipeline/retrieve.py` — given a query, returns top-k chunks (support both vector-only and
  hybrid BM25+vector retrieval)
- `pipeline/generate.py` — sends query + context to the LLM via Ollama, returns response;
  also supports a "no context" baseline mode
- `eval/build_questions.py` — generates seen/unseen question sets with reference answers
- `eval/run_eval.py` — runs baseline vs. RAG across a range of k values, records scores
- `eval/score.py` — computes cosine similarity AND LLM-as-judge score for each response

---

## 4. Evaluation Design

### Question sets
- **Seen set**: questions about facts predating the model's cutoff (model should already know
  these; RAG should help marginally, not hurt)
- **Unseen set**: questions strictly about post-cutoff facts covered in the corpus (model must
  rely on retrieved context to answer correctly — this is the headline result)

Use GPT-5 or Claude to generate the question/reference-answer sets, same approach as last time,
but explicitly instruct it to generate questions ONLY answerable from the loaded corpus content.

### Metrics
- **Cosine similarity** between generated answer and reference answer (as before)
- **LLM-as-judge**: prompt a strong model to rate factual correctness/faithfulness 1–5 against
  the reference answer — add this as a new metric, since it catches meaning-correct-but-
  differently-phrased answers that cosine similarity misses
- **k sweep**: run k = 1, 3, 5, 7 for both seen and unseen sets; plot average score vs. k for
  baseline and RAG

### Success criteria
- RAG substantially outperforms baseline on unseen questions (near-zero baseline expected)
- k-sweep curve continues improving further than it did in the original project (validates that a
  focused corpus raises the effective k ceiling)

---

## 5. Suggested Build Order (for Codex)

1. Set up Postgres + pgvector schema
2. Write dataset scraping/filtering script for the chosen topic + post-cutoff window
3. Empirically verify model cutoff with a handful of manual test questions
4. Write chunking + embedding + ingestion scripts, load corpus into DB
5. Write retrieval module (vector-only first, hybrid BM25 as a stretch goal)
6. Write generation module with baseline (no-context) and RAG (with-context) modes
7. Generate seen/unseen question + reference-answer sets
8. Write evaluation harness that sweeps k and records cosine + LLM-judge scores for both sets
9. Produce plots: baseline vs. RAG by k, seen vs. unseen comparison
10. Write up results, compare against original project's findings

---

## 6. Open Decisions to Resolve Before Coding

- [x] Topic: actively exploited cybersecurity vulnerabilities
- [x] Sources: CISA KEV JSON catalog enriched with the NVD CVE 2.0 API
- [x] Model: Llama 3 8B; documented cutoff March 2023
- [x] Target corpus size: approximately 4,000–5,000 chunks
- [x] Vector-only retrieval for v1; hybrid retrieval remains a stretch goal
