# RAGFuse

**RAGFuse** is a modular, vendor-agnostic Python toolkit for building Retrieval-Augmented Generation (RAG) systems fast.  
Swap embeddings, vector stores, and LLMs via config — run locally or with API providers.

---

## Features

- 🔌 **Pluggable providers**: Hugging Face embeddings, Chroma (now), Pinecone & Weaviate (now), OpenAI LLM (now), more coming.
- 🧱 **Simple pipeline**: `RAGPipeline.add_documents()` → `RAGPipeline.ask()`.
- 🖥️ **CLI & REST API**: Ingest and query from terminal or `/ingest` + `/query` endpoints.
- ⚙️ **Config-first**: Environment variables or YAML drive providers and options.
- 🚀 **Local or cloud**: Use local HF models (soon) or API LLMs (OpenAI today).

---

## Install

### With Poetry (recommended)

```bash
# base install
poetry install

# include optional API server deps (FastAPI, Uvicorn) if you want /ingest + /query
poetry install --with api
```

### Environment

Create a `.env` (see [.env.example](./.env.example)) and set at least:

```
OPENAI_API_KEY=sk-...
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_MODEL=gpt-4o
RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY=./chroma_db
TOKENIZERS_PARALLELISM=false
```

---

## Quickstart (CLI)

```bash
# Ingest a file into the default collection
poetry run ragfuse ingest docs/sample.txt

# Or specify collection / persist-dir (recommended to isolate runs)
poetry run ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db

# Ask a question
poetry run ragfuse ask "What is RAG?" --collection demo-v1 --persist-dir ./chroma_db

# Use hybrid search (BM25 + vector) with Weaviate
poetry run ragfuse ask "What is RAG?" --hybrid
```

---

## Quickstart (Python)

```python
from ragfuse.config import RAGConfig
from ragfuse.pipeline import RAGPipeline

cfg = RAGConfig.from_sources()  # loads env + optional YAML
pipe = RAGPipeline(cfg)

report = pipe.add_documents(["docs/sample.txt"])
print(report)

resp = pipe.ask("What is RAG?")
print(resp.answer)
print([s.metadata.get("source") for s in resp.sources])
```

---

## Quickstart (REST API)

Start the server:

```bash
poetry run ragfuse-api
# -> http://localhost:8000
# Swagger UI: http://localhost:8000/docs
```

### Endpoints

- `POST /ingest`  
  - Form fields:  
    - `files`: one or more `.txt` / `.pdf` uploads  
    - `collection` (optional): collection/bucket name  
    - `persist_dir` (optional): Chroma persist directory (for local dev)
- `GET /query`  
  - Query params:  
    - `question`: your question (string, required)  
    - `top_k`: number of chunks to retrieve (int, default 3)  
    - `hybrid`: enable hybrid search (bool, default false, Weaviate only)
    - `collection` (optional)  
    - `persist_dir` (optional): Chroma persist directory (for local dev)  
    - `filters` (optional): JSON metadata filter, URL-encoded (e.g., `{\"source\": \"docs/sample.txt\"}`)

- `POST /delete`  
  - Query params: `collection` (optional), `persist_dir` (optional)  
  - Body (JSON): `{ "ids": ["id1", "id2", ...] }`

- `POST /purge`  
  - Query params: `collection` (optional), `persist_dir` (optional)  
  - Body (JSON): `{ "confirm": true }`

**Examples**

```bash
# Ingest
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "files=@docs/sample.txt" \
  -F "collection=demo-v1" \
  -F "persist_dir=./chroma_db"

# Query
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG%3F&top_k=3&collection=demo-v1&persist_dir=./chroma_db"

# Query with hybrid search
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG&top_k=3&hybrid=true"

# Query with metadata filter
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG%3F&filters=%7B%5C"source%5C":%20%5C"docs/sample.txt%5C"%7D"
```

---

## Testing

Run the unit tests (no network required):

```bash
poetry run pytest -v
```

Notes:
- Tests stub the OpenAI client and Chroma backend; they are fast and offline-friendly.
- Verify your environment: `poetry run python scripts/verify_requirements.py`.

---

## Developers

For local development, see CONTRIBUTING.md for full details.

- Setup: `poetry install` (and `poetry install --with api` for REST server)
- Environment: copy `env.example` to `.env` and set keys
- CLI: `poetry run ragfuse --help`
- API: `poetry run ragfuse-api` then visit `http://localhost:8000/docs`
- Tests: `poetry run pytest -v`
- Sanity: `poetry run python scripts/verify_requirements.py`

---

## Configuration

RAGFuse reads from **environment variables** (and later YAML). Common vars:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key for OpenAI (when `llm.provider=openai`) |
| `RAGFUSE_LLM_PROVIDER` | e.g., `openai` |
| `RAGFUSE_LLM_MODEL` | e.g., `gpt-4o` |
| `RAGFUSE_VECTOR_STORE_PROVIDER` | `chroma` \| `pinecone` \| `weaviate` |
| `RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY` | Chroma persistence folder (e.g., `./chroma_db`) |
| `RAGFUSE_EMBEDDINGS_MODEL` | HF sentence-transformer model (default `all-MiniLM-L6-v2`) |
| **Pinecone** | |
| `RAGFUSE_VECTOR_STORE_PINECONE_API_KEY` | `pcsk_...` |
| `RAGFUSE_VECTOR_STORE_PINECONE_INDEX` | `your-index` |
| `RAGFUSE_VECTOR_STORE_PINECONE_NAMESPACE` | `default` (or team/project) |
| `RAGFUSE_VECTOR_STORE_PINECONE_ENVIRONMENT` | `us-east-1` (or your region) |
| **Weaviate** | |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_URL` | `https://<cluster-id>.<region>.weaviate.cloud` |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_API_KEY` | `<wcs-api-key>` |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_CLASS` | `RAGFuseDocuments` |
| `TOKENIZERS_PARALLELISM` | set `false` to silence HF tokenizers warning |

**YAML (optional, coming soon):**

```yaml
embeddings:
  provider: huggingface
  model: sentence-transformers/all-MiniLM-L6-v2

vector_store:
  provider: chroma
  collection: demo-v1
  persist_directory: ./chroma_db

llm:
  provider: openai
  model: gpt-4o
  temperature: 0.1
  max_tokens: 1000
```

---

## Project Structure

```ragfuse/
  api/
    server.py                # FastAPI app
  embeddings/
    huggingface.py           # Embedding provider
  llms/
    openai_llm.py            # OpenAI provider
  providers/
    registry.py              # Creates providers from config
  retrievers/
    chroma.py                # Chroma vector store adapter
    pinecone_store.py        # Pinecone vector store adapter
    weaviate_store.py        # Weaviate vector store adapter
  utils/
    processors.py            # PDF/Text processors
  config.py                  # RAGConfig
  interfaces.py              # Provider ABCs
  models.py                  # Dataclasses & exceptions
  pipeline.py                # RAGPipeline
examples/
  pipeline_demo.py
docs/
  sample.txt
```

---

### Metadata filters

You can restrict retrieval by metadata (e.g., source filename, chunk index).

**CLI**

```bash
# key=value (repeatable)
poetry run ragfuse ask "What is RAG?" --filter source=docs/sample.txt --filter chunk_index=0

# JSON
poetry run ragfuse ask "What is RAG?" --filter-json '{"source":"docs/sample.txt"}'
```


---

## Roadmap

- LLMs (APIs): Anthropic, Gemini, Mistral, Groq, Cohere
- Local LLMs: HF Transformers, Ollama / vLLM
- Dedupe on ingest, metadata filters, chain templates
- Streaming responses: Add streaming support in OpenAI provider (with callbacks)
- Chroma optimization: Avoid double-embedding by delegating embedding fully to store

---

## License

MIT — see [LICENSE](./LICENSE).
