# Resident Evil RAG archive

This directory preserves the original portfolio topic before the main project
was migrated to CISA Known Exploited Vulnerabilities. It contains the static
GitHub Pages demo, its 25 unseen questions and answers, the question-generation
prompt, and the topic-specific MediaWiki ingestion/cutoff scripts.

Final recorded experiment statistics:

- 5,159 embedded chunks from 1,314 source pages
- 50 evaluation questions: 25 seen and 25 unseen
- 300 responses: baseline plus RAG at k = 1, 3, 5, 8, and 10
- Best unseen mean cosine similarity: 0.597 at k = 3
- Unseen baseline mean cosine similarity: 0.117

Generated raw pages, processed chunks, embeddings, and database credentials are
not duplicated here. They remain excluded from Git by the repository ignore
rules. The archived demo is fully static and needs no database connection.
