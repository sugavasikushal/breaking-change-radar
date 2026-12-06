# Breaking Change Radar
![Demo](screenshots/demo.png)
A RAG (Retrieval-Augmented Generation) tool that answers "what will break when I upgrade this library?" using official release notes.

## Problem

Dependabot tells you a new version exists. It does not tell you what will actually break in your code, or why. This project retrieves the relevant breaking changes from release notes and explains them with a local LLM.

## Results

Evaluated on a small test set of 5 questions (hit rate = the correct chunk appears in the top 6 results).

| Retrieval method | Hit rate |
|---|---|
| Vector search only (fixed 800 chunks) | 2/5 (40%) |
| Hybrid (vector + BM25) | 4/5 (80%) |
| Hybrid + heading chunks (1200) | 4/5 (80%) |
| Hybrid + heading chunks (800), 10 questions | 9/10 (90%) |
| Hybrid + heading chunks + reranker, 10 questions | 10/10 (100%) |

## What I learned

- Raw web pages contain junk (menus, sidebars). Cleaning the data improved retrieval.
- Query wording matters: "backwards incompatible API changes" retrieved better than "breaking changes".
- Vector search misses exact names like `Int64Index`. Adding BM25 keyword search fixed this.
- A small local model (llama3.2, 3B) sometimes writes wrong answers even when retrieval is correct.
- Fixed-size chunking can split a section in half. Next step: split by headings.
- Chunk size matters: heading-based chunks at 1200 chars scored 4/5, at 800 chars scored 5/5. Test set is small (5 questions), so a larger set is needed to confirm.

## Tech stack

Python, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, rank-bm25, Ollama (llama3.2)

## How to run

1. `python3 -m venv venv && source venv/bin/activate`
2. `pip install sentence-transformers chromadb rank-bm25 ollama`
3. Install Ollama and run `ollama pull llama3.2`
4. Put pandas 2.0.0 release notes in `data/pandas_2.0.md`
5. `python3 rag.py`

## Roadmap

- [ ] Split chunks by headings
- [ ] Bigger test set (30+ questions)
- [ ] Support more libraries with version metadata
- [ ] Reranker
- [ ] FastAPI + simple UI