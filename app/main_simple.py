from pathlib import Path

import requests
import chromadb
import gradio as gr
from chromadb.utils import embedding_functions


ROOT = Path(__file__).resolve().parent.parent

MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"


# Load embedding model
embedding_model = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)


# Connect to vector database
client = chromadb.PersistentClient(
    path=str(ROOT / "db_simple")
)

collection = client.get_collection(
    name="university_knowledge",
    embedding_function=embedding_model
)


def answer_question(question):

    # 1. Retrieve relevant document
    results = collection.query(
        query_texts=[question],
        n_results=1
    )

    context = results["documents"][0][0]

    # 2. Construct the augmented prompt
    prompt = f"""
Answer the question using only the provided context.
If the answer is not in the context, say you do not know.

Context:
{context}

Question:
{question}

Answer:
"""

    # 3. Send prompt to Llama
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

    # 4. Extract generated answer
    answer = response.json()["response"]

    return answer, context


# 5. Create Gradio interface
demo = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Your question"),
    outputs=[
        gr.Textbox(label="Generated answer"),
        gr.Textbox(label="Retrieved context")
    ],
    title="University Academic Assistant",
    description="Simple RAG using Llama 3.2 and ChromaDB"
)


if __name__ == "__main__":
    demo.launch(server_port=8000)