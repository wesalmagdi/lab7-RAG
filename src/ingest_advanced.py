from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions


# 1. Project paths
ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "advanced_documents.txt"
DB_PATH = ROOT / "db_advanced"


# 2. Initialize Ollama embedding model
embedding_model = embedding_functions.OllamaEmbeddingFunction(
    model_name="bge-m3",
    url="http://localhost:11434/api/embeddings"
)


# 3. Initialize ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name="university_advanced",
    embedding_function=embedding_model,
    metadata={"hnsw:space": "cosine"}
)


# 4. Overlapping chunking
def chunk_text(text, chunk_size=1000, overlap=100):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap size")

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


# 5. Read and split document
text = DOC_PATH.read_text(encoding="utf-8")

chunks = chunk_text(
    text,
    chunk_size=1000,
    overlap=100
)

print(f"Total chunks: {len(chunks)}")


# 6. Batch ingestion
batch_size = 50

for i in range(0, len(chunks), batch_size):

    batch = chunks[i:i + batch_size]

    ids = [
        f"advanced_{j}"
        for j in range(i, i + len(batch))
    ]

    collection.upsert(
        documents=batch,
        ids=ids
    )

    print(f"Ingested {i + len(batch)}/{len(chunks)}")


# 7. Verify ingestion
print("Stored documents:", collection.count())
print("Database location:", DB_PATH)