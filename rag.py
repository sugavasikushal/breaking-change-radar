from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

# Part 1: Load + Clean
lines = Path("data/pandas_2.0.md").read_text(encoding="utf-8").splitlines()
text = "\n".join(lines[126:2461])
print("Total characters:", len(text))

# Part 2: Chunk
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

chunks = chunk_text(text)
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
    metadatas=[{"library": "pandas", "version": "2.0.0"} for _ in chunks],
)
print("Stored chunks in database:", collection.count())

# Part 4: Retrieve
question = "What are the backwards incompatible API changes in pandas 2.0.0?"
question_embedding = model.encode([question]).tolist()

results = collection.query(
    query_embeddings=question_embedding,
    n_results=3,
)

print("\nQuestion:", question)
for i, doc in enumerate(results["documents"][0]):
    print(f"\n--- Result {i+1} ---")
    print(doc[:300])

# Part 5: Answer with Ollama (free, local)
context = "\n\n---\n\n".join(results["documents"][0])

prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""

response = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": prompt}],
)

print("\n=== ANSWER ===")
print(response["message"]["content"])

# Part 5b: Hybrid search (vector + BM25)
from rank_bm25 import BM25Okapi

tokenized_chunks = [c.lower().split() for c in chunks]
bm25 = BM25Okapi(tokenized_chunks)

def hybrid_search(question, k=6):
    # Vector search ranking
    emb = model.encode([question]).tolist()
    vec = collection.query(query_embeddings=emb, n_results=20)
    vec_ids = [int(i) for i in vec["ids"][0]]

    # BM25 ranking
    scores = bm25.get_scores(question.lower().split())
    bm25_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:20]

    # Combine both rankings (Reciprocal Rank Fusion)
    fused = {}
    for rank, i in enumerate(vec_ids):
        fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    for rank, i in enumerate(bm25_ids):
        fused[i] = fused.get(i, 0) + 1 / (60 + rank)

    best = sorted(fused, key=fused.get, reverse=True)[:k]
    return [chunks[i] for i in best]

# Part 6: Evaluation
test_set = [
    {"question": "What changed about datetime resolution?", "keyword": "datetime64[s]"},
    {"question": "Which index classes were removed?", "keyword": "Int64Index"},
    {"question": "What is the copy-on-write feature?", "keyword": "Copy-on-Write"},
    {"question": "What are the new pyarrow dtype options?", "keyword": "pyarrow"},
    {"question": "What changed in the default for numeric_only?", "keyword": "numeric_only"},
]

hits = 0
for item in test_set:
    docs = hybrid_search(item["question"], k=6)
    found = any(item["keyword"] in doc for doc in docs)
    print(found, "-", item["question"])
    if found:
        hits += 1

print("Hit rate:", hits, "/", len(test_set))

# Part 7: Metadata filter test
emb = model.encode(["What changed in datetime resolution?"]).tolist()
filtered = collection.query(
    query_embeddings=emb,
    n_results=3,
    where={"$and": [{"library": "pandas"}, {"version": "2.0.0"}]},
)
print("\nFiltered results:", len(filtered["documents"][0]))