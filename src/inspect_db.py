from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent.parent

embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

client = chromadb.PersistentClient(
    path=str(ROOT / "db_simple")
)

collection = client.get_collection(
    name="university_knowledge",
    embedding_function=embedding_model
)

print("Total documents:", collection.count())

data = collection.get(
    include=["documents", "embeddings"]
)

for i in range(len(data["ids"])):
    print("\nID:", data["ids"][i])
    print("Document:", data["documents"][i])
    print("Embedding dimensions:", len(data["embeddings"][i]))
    print("First 5 values:", data["embeddings"][i][:5])

query = "How many credit hours do I need to graduate?"

results = collection.query(
    query_texts=[query],
    n_results=1
)

print("\nQuestion:", query)
print("Retrieved document:", results["documents"][0][0])
print("Distance:", results["distances"][0][0])