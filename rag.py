from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import chromadb
import ollama

# Part 1: Load + Clean (two versions)
def load_clean(path, start, end):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start - 1:end])

docs = [
    {"library": "pandas", "version": "2.0.0",
     "text": load_clean("data/pandas_2.0.md", 127, 2461)},
    {"library": "pandas", "version": "2.1.0",
     "text": load_clean("data/pandas_2.1.md", 127, 1882)},
]
for d in docs:
    print(d["version"], "characters:", len(d["text"]))

# Part 2: Chunk by headings
HEADINGS = {
    "Enhancements",
    "Notable bug fixes",
    "Backwards incompatible API changes",
    "Increased minimum versions for dependencies",
    "Other API changes",
    "Deprecations",
    "Removal of prior version deprecations/changes",
    "Performance improvements",
    "Bug fixes",
    "Other",
    "Contributors",
}

def split_by_headings(text, max_size=800):
    sections = []
    current_heading = "Intro"
    current_lines = []
    for line in text.splitlines():
        if line.strip() in HEADINGS:
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines)))
            current_heading = line.strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines)))

    chunks = []
    for heading, body in sections:
        start = 0
        while start < len(body):
            piece = body[start:start + max_size]
            chunks.append(f"[{heading}]\n{piece}")
            start += max_size - 100
    return chunks

chunks = []
metadatas = []
for d in docs:
    for c in split_by_headings(d["text"]):
        chunks.append(c)
        metadatas.append({"library": d["library"], "version": d["version"]})
print("Total chunks:", len(chunks))

# Part 3: Embed + Store
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks).tolist()

client = chromadb.Client()
collection = client.create_collection("pandas_notes")
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadatas,
)
print("Stored chunks in database:", collection.count())
# Part 4: Hybrid search (vector + BM25, version-aware)
tokenized_chunks = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)

def hybrid_search(question, k=6, version=None):
    emb = model.encode([question]).tolist()
    where = {"version": version} if version else None
    vec = collection.query(query_embeddings=emb, n_results=20, where=where)
    vec_ids = [int(i) for i in vec["ids"][0]]

    allowed = [i for i, m in enumerate(metadatas)
               if version is None or m["version"] == version]
    scores = bm25.get_scores(question.lower().split())
    bm25_ids = sorted(allowed, key=lambda i: scores[i], reverse=True)[:20]

    fused = {}
    for rank, i in enumerate(vec_ids):
        fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    for rank, i in enumerate(bm25_ids):
        fused[i] = fused.get(i, 0) + 1 / (60 + rank)

    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [chunks[i] for i in best]
# Part 5: Reranker
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rewrite_query(question):
    prompt = f"""Rewrite this developer question as a short search query.
Use technical keywords likely found in pandas release notes
(function names, dtype names, error names). Output only the query.

Question: {question}"""
    r = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )
    return r["message"]["content"].strip()

def search_with_rerank(question, k=6, version=None, candidates=20, rewrite=True):
    cands = hybrid_search(question, k=candidates, version=version)
    if rewrite:
        rewritten = rewrite_query(question)
        for c in hybrid_search(rewritten, k=candidates, version=version):
            if c not in cands:
                cands.append(c)
    scores = reranker.predict([(question, c) for c in cands])
    ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:k]]

# Part 6: Answer with Ollama
def answer(question, version):
    context = "\n\n---\n\n".join(search_with_rerank(question, k=6, version=version))
    prompt = f"""Answer the question using the context below.
Be direct and short. If the context describes the behavior (even briefly, like "raises an error"), state it.
Say "I don't know" only if the context has nothing related to the question.

Context:
{context}

Question: {question}"""
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]
# Part 7: Demo + Evaluation (runs only when you run rag.py directly)
if __name__ == "__main__":
    question = "What are the backwards incompatible API changes in pandas 2.0.0?"
    print("\nQuestion:", question)
    print("\n=== ANSWER ===")
    print(answer(question, version="2.0.0"))

    test_set = [
        {"question": "What changed about datetime resolution?", "keyword": "datetime64[s]"},
        {"question": "Which index classes were removed?", "keyword": "Int64Index"},
        {"question": "What is the copy-on-write feature?", "keyword": "Copy-on-Write"},
        {"question": "What are the new pyarrow dtype options?", "keyword": "pyarrow"},
        {"question": "What changed in the default for numeric_only?", "keyword": "numeric_only"},
        {"question": "Which pip extras can be installed?", "keyword": "performance"},
        {"question": "What happens when creating an Index with float16?", "keyword": "float16"},
        {"question": "Which read functions got the dtype_backend argument?", "keyword": "dtype_backend"},
        {"question": "What dtype do sparse from_coo index levels have now?", "keyword": "from_coo"},
        {"question": "How do numeric datetime attributes of DatetimeIndex behave now?", "keyword": "DatetimeIndex"},
    ]

    hits = 0
    for item in test_set:
        found_docs = search_with_rerank(item["question"], k=6, version="2.0.0")
        found = any(item["keyword"] in doc for doc in found_docs)
        print(found, "-", item["question"])
        if found:
            hits += 1
    print("Hit rate:", hits, "/", len(test_set))
    # Part 7: Demo + Evaluation (runs only when you run rag.py directly)
if __name__ == "__main__":
    question = "What are the backwards incompatible API changes in pandas 2.0.0?"
    print("\nQuestion:", question)
    print("\n=== ANSWER ===")
    print(answer(question, version="2.0.0"))

    test_set = [
        {"question": "What changed about datetime resolution?", "keyword": "datetime64[s]"},
        {"question": "Which index classes were removed?", "keyword": "Int64Index"},
        {"question": "What is the copy-on-write feature?", "keyword": "Copy-on-Write"},
        {"question": "What are the new pyarrow dtype options?", "keyword": "pyarrow"},
        {"question": "What changed in the default for numeric_only?", "keyword": "numeric_only"},
        {"question": "Which pip extras can be installed?", "keyword": "performance"},
        {"question": "What happens when creating an Index with float16?", "keyword": "float16"},
        {"question": "Which read functions got the dtype_backend argument?", "keyword": "dtype_backend"},
        {"question": "What dtype do sparse from_coo index levels have now?", "keyword": "from_coo"},
        {"question": "How do numeric datetime attributes of DatetimeIndex behave now?", "keyword": "DatetimeIndex"},
    ]

    hits = 0
    for item in test_set:
        found_docs = search_with_rerank(item["question"], k=6, version="2.0.0")
        found = any(item["keyword"] in doc for doc in found_docs)
        print(found, "-", item["question"])
        if found:
            hits += 1
    print("Hit rate:", hits, "/", len(test_set))