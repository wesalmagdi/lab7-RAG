from pathlib import Path

import requests
import chromadb
import gradio as gr
from chromadb.utils import embedding_functions


ROOT = Path(__file__).resolve().parent.parent

MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"


# 1. Load the same embedding model used in ingestion
embedding_model = embedding_functions.OllamaEmbeddingFunction(
    model_name="bge-m3",
    url="http://localhost:11434/api/embeddings"
)


# 2. Connect to the advanced database
client = chromadb.PersistentClient(
    path=str(ROOT / "db_advanced")
)

collection = client.get_collection(
    name="university_advanced",
    embedding_function=embedding_model
)


def answer_question(question):

    if not question.strip():
        return "Please enter a question.", ""

    # 3. Retrieve the three most relevant chunks
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    chunks = results["documents"][0]

    # 4. Combine retrieved chunks
    context = "\n\n".join(chunks)

    # 5. Construct the augmented prompt
    prompt = f"""
Answer the question using only the provided context.
If the answer is not in the context, say you do not know.

Context:
{context}

Question:
{question}

Answer:
"""

    # 6. Generate answer using Llama
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=120
    )

    response.raise_for_status()

    answer = response.json()["response"]

    return answer, context


# 7. Create Gradio interface
demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Your question"),
    outputs=[
        gr.Textbox(label="Generated answer"),
        gr.Textbox(label="Retrieved context", lines=15)
    ],
    title="Advanced University Academic Assistant",
    description="Advanced RAG using BGE-M3, Llama 3.2 and ChromaDB"
)


if __name__ == "__main__":
    demo.launch(server_port=8001)