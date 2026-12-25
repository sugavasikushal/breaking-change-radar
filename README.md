# Breaking Change Radar

![Demo](screenshots/demo.png)

A RAG (Retrieval-Augmented Generation) tool that answers "what will break when I upgrade this library?" using official release notes.

## Problem

Dependabot tells you a new version exists. It does not tell you what will actually break in your code, or why. This project retrieves the relevant breaking changes from release notes and explains them with a local LLM.

## Results

Evaluated on small test sets (5 questions for the first three rows, 10 questions for the last two). Hit rate = the correct chunk appears in the top 6 results.

| Retrieval method | Hit rate |
|---|---|
| Vector search only (fixed 800 chunks) | 2/5 (40%) |
| Hybrid (vector + BM25) | 4/5 (80%) |
| Hybrid + heading chunks (1200) | 4/5 (80%) |
| Hybrid + heading chunks (800), 10 questions | 9/10 (90%) |
| Hybrid + heading chunks + reranker, 10 questions | 10/10 (100%) |

## Features

- Version-aware retrieval (pandas 2.0.0 and 2.1.0) using metadata filters
- Hybrid search (vector + BM25) with a cross-encoder reranker
- Heading-based chunking
- Upgrade check: shows what could break when moving from one version to another
- Streamlit web UI that shows answers with source chunks

## What I learned

- Raw web pages contain junk (menus, sidebars). Cleaning the data improved retrieval.
- Query wording matters: "backwards incompatible API changes" retrieved better than "breaking changes".
- Vector search misses exact names like `Int64Index`. Adding BM25 keyword search fixed this.
- A small local model (llama3.2, 3B) sometimes writes wrong answers even when retrieval is correct.
- Fixed-size chunking can split a section in half. Splitting by headings fixed this.
- Chunk size matters: heading-based chunks at 1200 chars scored 4/5, at 800 chars scored 5/5.
- A cross-encoder reranker fixed the one remaining miss (float16 question).
- Test set is small (10 questions) and partly used for tuning, so 100% may be optimistic. Next step: 30+ fresh questions.
- Debugging a "I don't know" answer: retrieval had the right chunk at rank 1, but the 3B model got confused by 5 noisy chunks. Query rewriting + passing only the top 2 chunks to the LLM fixed it. (Evaluation uses top 6 for hit rate; the UI uses top 2 for generation.)
- Known limitation: questions worded very differently from the release notes can still miss. Next step: a larger, more varied test set.
- After adding query rewriting, 5 freshly worded questions (e.g. "What happened to Int64Index") were all answered correctly in a manual check. This is a small manual test, not a full evaluation.

## Limitations

- Test set is small (10 questions) and partly used for tuning, so 100% may be optimistic.
- Questions worded very differently from the release notes can still miss. Next step: a larger, more varied test set and more query rewriting.
- Hit rate measures retrieval only, not answer quality. The 3B local model sometimes writes wrong or confused answers.
- Only pandas 2.0.0 and 2.1.0 are supported, and the release notes are added manually.

## Tech stack

Python, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, rank-bm25, Ollama (llama3.2), Streamlit

## How to run

1. `python3 -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. Install Ollama and run `ollama pull llama3.2`
4. Put pandas 2.0.0 and 2.1.0 release notes in `data/pandas_2.0.md` and `data/pandas_2.1.md`
5. `python3 rag.py` (runs demo + evaluation)
6. `streamlit run app.py` (web UI)

## Roadmap

- [x] Split chunks by headings
- [x] Reranker
- [x] Simple UI (Streamlit)
- [x] Version metadata + upgrade check
- [ ] Bigger test set (30+ fresh questions)
- [ ] Support more libraries (numpy, pydantic)
- [ ] Auto-fetch changelogs from GitHub releases
