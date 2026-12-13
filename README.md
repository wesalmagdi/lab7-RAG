# University Academic Assistant : RAG

An implementation of Simple and Advanced Retrieval-Augmented Generation (RAG) using local language models, vector embeddings, ChromaDB, and Gradio.

## Technologies

- **LLM:** Llama 3.2 3B
- **Simple embedding model:** BAAI/bge-small-en-v1.5
- **Advanced embedding model:** BGE-M3
- **Vector database:** ChromaDB
- **Model serving:** Ollama
- **User interface:** Gradio
- **Language:** Python 3.11

## System Comparison

| Feature | Simple RAG | Advanced RAG |
|---|---|---|
| Chunking | Line-based | Overlapping windows |
| Chunk size | One line | 1,000 characters |
| Overlap | None | 100 characters |
| Retrieval | Top 1 | Top 3 |
| Ingestion | Single operation | Batch processing |
| Port | 8000 | 8001 |

## Installation and Execution

### 1. Activate the environment

```bash
micromamba activate ai
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Download Ollama models

```bash
ollama pull llama3.2:3b
ollama pull bge-m3
```

### 4. Start Ollama

```bash
ollama serve
```

Skip this command if Ollama is already running.

Verify the connection:

```bash
curl http://localhost:11434/api/tags
```

### 5. Simple RAG

Ingest the knowledge base:

```bash
python src/ingest_simple.py
```

Inspect the vector database:

```bash
python src/inspect_db.py
```

Launch the application:

```bash
python app/main_simple.py
```

Access the interface at http://localhost:8000.

### 6. Advanced RAG

Open a separate terminal and activate the environment:

```bash
micromamba activate ai
```

Ingest the advanced knowledge base:

```bash
python src/ingest_advanced.py
```

Launch the application:

```bash
python app/main_advanced.py
```

Access the interface at http://localhost:8001.

## Example Questions

- What is the minimum GPA required for graduation?
- How many credit hours are required for graduation?
- What are all the graduation requirements?
- What happens during academic probation?
- What are the library borrowing rules?
- Who is the university president?

## Dataset

Both systems use fictional university academic policies. The advanced knowledge base contains additional information and more detailed policies.

## Limitations

The two systems use different embedding models, chunking strategies, retrieval counts, and knowledge bases. Therefore, their comparison demonstrates functional differences rather than an isolated evaluation of retrieval performance.

The vector databases are generated locally during ingestion and are excluded from version control.