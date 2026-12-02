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