from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions


# 1. Define project paths
ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "knowledge.txt"
DB_PATH = ROOT / "db_simple"


# 2. Load our embedding model
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)


# 3. Initialize persistent ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name="university_knowledge",
    embedding_function=embedding_model,
    metadata={"hnsw:space": "cosine"}
)


# 4. Read the document
text = DOC_PATH.read_text(encoding="utf-8")


# 5. Split the document into individual chunks
chunks = [
    line.strip()
    for line in text.splitlines()
    if line.strip()
]


# 6. Generate unique IDs
ids = [f"chunk_{i}" for i in range(len(chunks))]


# 7. Generate embeddings and store documents
collection.upsert(
    documents=chunks,
    ids=ids
)


# 8. Verify ingestion
print(f"Processed chunks: {len(chunks)}")
print(f"Stored documents: {collection.count()}")
print(f"Database location: {DB_PATH}")