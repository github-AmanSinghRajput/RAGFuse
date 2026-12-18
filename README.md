# RAGFuse

[![PyPI](https://img.shields.io/pypi/v/ragfuse-ai)](https://pypi.org/project/ragfuse-ai/)
[![Python](https://img.shields.io/pypi/pyversions/ragfuse-ai)](https://pypi.org/project/ragfuse-ai/)
[![CI](https://github.com/github-AmanSinghRajput/RAGFuse/actions/workflows/ci.yml/badge.svg)](https://github.com/github-AmanSinghRajput/RAGFuse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/LICENSE)

**RAGFuse** is a modular, vendor-agnostic Python toolkit for building Retrieval-Augmented Generation (RAG) systems fast.  
Swap embeddings, vector stores, and LLMs via config — run locally or with API providers.

```bash
pip install ragfuse-ai
```

---

## Features

- 🔌 **Pluggable providers**: Hugging Face embeddings; Chroma, Pinecone, Weaviate and Qdrant vector stores; OpenAI, Claude (Anthropic), Gemini (Google), LM Studio, Ollama and local Hugging Face LLMs, plus hosted OpenAI-compatible APIs through a base URL.
- 📄 **Scanned PDFs and images**: the optional `ocr` extra reads pages without a text layer, and PNG and JPEG files, with Docling ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md)).
- 🧱 **Simple pipeline**: `RAGPipeline.add_documents()` → `RAGPipeline.ask()`.
- 🖥️ **CLI & REST API**: Ingest and query from terminal or `/ingest` + `/query` endpoints.
- ⚙️ **Config-first**: Environment variables, YAML, or explicit Python overrides drive providers and options.
- 🚀 **Local or cloud**: Run a local Hugging Face model on CPU, CUDA or Apple Silicon, or call an API LLM.
- 🏠 **Local LLMs**: LM Studio (OpenAI-compatible) and Ollama (native API).
- 🌐 **Use over LAN**: Run model on one machine, query from another.

---

## Install

Python 3.11 or newer.

```bash
pip install ragfuse-ai
```

The package installs as `ragfuse-ai`; you import it as `ragfuse` and run it as `ragfuse`.
Add extras for what you use:

| Extra | Adds | Install |
|---|---|---|
| `api` | REST server (`ragfuse serve`) | `pip install "ragfuse-ai[api]"` |
| `pinecone` | Pinecone vector store | `pip install "ragfuse-ai[pinecone]"` |
| `weaviate` | Weaviate vector store | `pip install "ragfuse-ai[weaviate]"` |
| `qdrant` | Qdrant vector store, embedded or server ([setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/vector-qdrant.md)) | `pip install "ragfuse-ai[qdrant]"` |
| `ocr` | Scanned PDF pages and PNG/JPEG images, read with Docling and RapidOCR ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md)) | `pip install "ragfuse-ai[ocr]"` |
| `hf-local` | Local Hugging Face LLM on GPU / Apple Silicon | `pip install "ragfuse-ai[hf-local]"` |
| `anthropic` | Claude as the LLM ([setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/llm-anthropic.md)) | `pip install "ragfuse-ai[anthropic]"` |
| `gemini` | Gemini as the LLM ([setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/llm-gemini.md)) | `pip install "ragfuse-ai[gemini]"` |

Combine them: `pip install "ragfuse-ai[api,pinecone]"`.

To work on RAGFuse itself, clone the repo and run `poetry install --all-extras` (or `pip install -e ".[api,dev]"`).

### Environment

Create a `.env` in the folder you run RAGFuse from (see [env.example](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/env.example)) and set at least:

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
ragfuse ingest docs/sample.txt
# Ingesting the same file again updates its chunks; it never stores them twice.

# Or specify collection / persist-dir (recommended to isolate runs)
ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db

# Ask a question
ragfuse ask "What is RAG?" --collection demo-v1 --persist-dir ./chroma_db

# Use hybrid search (BM25 + vector) with Weaviate
ragfuse ask "What is RAG?" --hybrid

# Start the REST API server
ragfuse serve
```

---

## Local LLMs (LAN)

Run your LLM locally and access it from another machine over LAN. Two options:

### LM Studio (OpenAI-compatible)

```
# on Windows host (LM Studio):
# Start server, load model (e.g., qwen2.5-7b-instruct), note host IP: 192.168.1.7:1234

# on Mac (client):
source ./env.lmstudio.sh
ragfuse ingest docs/sample.txt --collection demo --persist-dir ./chroma_db
ragfuse ask "What is RAG?" --collection demo --persist-dir ./chroma_db
```

`env.lmstudio.sh` sets:
- `RAGFUSE_LLM_PROVIDER=openai`
- `RAGFUSE_LLM_MODEL=qwen2.5-7b-instruct`
- `OPENAI_API_KEY=lm-studio`
- `RAGFUSE_LLM_API_BASE_URL=http://<WIN-IP>:1234/v1`
# (Optional for other tooling):
# OPENAI_BASE_URL=http://<WIN-IP>:1234/v1

### Ollama (native API)

```
# on Windows host:
setx OLLAMA_HOST "0.0.0.0:11434"
ollama serve
# pull a model:
ollama pull qwen2.5:7b-instruct

# on Mac (client):
source ./env.ollama.sh
ragfuse ask "What is RAGFuse?" --collection demo --persist-dir ./chroma_db
```

`env.ollama.sh` sets:
- `RAGFUSE_LLM_PROVIDER=ollama`
- `RAGFUSE_LLM_MODEL=qwen2.5:7b-instruct`
- `OLLAMA_BASE_URL=http://<WIN-IP>:11434`

See also: `docs/local-llms.md`, provider docs under `docs/providers`, and `docs/networking.md`.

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
pip install "ragfuse-ai[api]"
ragfuse serve
# or
ragfuse-api
# -> http://127.0.0.1:8000
# Swagger UI: http://localhost:8000/docs
# ReDoc: http://localhost:8000/redoc
```

Developers can open `/docs` in the browser and execute requests directly against the API.

The server listens on `127.0.0.1` (this machine only) by default. To serve other machines, set
`RAGFUSE_API_HOST=0.0.0.0` together with `RAGFUSE_API_AUTH_ENABLED=true` and a token; RAGFuse logs a
warning if it is reachable from the network without one.

### Endpoints

- `GET /health`
  - Returns: `{ "status": "ok", "version": "1.0.0" }`
- `POST /ingest`  
  - Form fields:  
    - `files`: one or more `.txt` / `.pdf` / `.docx` uploads (sources are recorded under the uploaded file name). To accept `.png` / `.jpg` / `.jpeg`, add them to `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS` and install the `ocr` extra ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md))  
    - `collection` (optional): collection/bucket name  
    - `persist_dir` (optional): must match the server's configured Chroma directory
- `POST /query`
  - JSON body:
    - `question`: your question (string, required)
    - `top_k`: number of chunks to retrieve (int, 1–50, default 3)
    - `hybrid`: enable hybrid search (bool, default false, Weaviate only)
    - `collection` (optional)
    - `persist_dir` (optional): must match the server's configured Chroma directory
    - `filters` (optional): metadata filter object (e.g., `{ "source": "docs/sample.txt" }`)
- `GET /query`
  - Query params for compatibility:
    - `question`: your question (string, required)  
    - `top_k`: number of chunks to retrieve (int, 1–50, default 3)  
    - `hybrid`: enable hybrid search (bool, default false, Weaviate only)
    - `collection` (optional)  
    - `persist_dir` (optional): must match the server's configured Chroma directory  
    - `filters` (optional): JSON metadata filter, URL-encoded (e.g., `{\"source\": \"docs/sample.txt\"}`)

- `POST /delete`  
  - Query params: `collection` (optional), `persist_dir` (optional)  
  - Body (JSON): `{ "ids": ["id1", "id2", ...] }`

- `POST /purge`  
  - Query params: `collection` (optional), `persist_dir` (optional)  
  - Body (JSON): `{ "confirm": true }`

Protected deployments:
- Send `Authorization: Bearer <token>` or `X-API-Key: <token>` when API auth is enabled.
- Swagger UI lets you set these headers manually per request.
- Callers can choose a `collection` (letters, numbers, `-` and `_`, up to 63 characters) but never a
  directory on the server: the vector store location is set on the server only.

**Examples**

```bash
# Health
curl "http://127.0.0.1:8000/health"

# Ingest
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "files=@docs/sample.txt" \
  -F "collection=demo-v1" \
  -F "persist_dir=./chroma_db"

# Query (POST)
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is RAG?","top_k":3,"collection":"demo-v1","persist_dir":"./chroma_db"}'

# Query with hybrid search (GET compatibility path)
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG&top_k=3&hybrid=true"

# Query with metadata filter
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG%3F&filters=%7B%5C"source%5C":%20%5C"docs/sample.txt%5C"%7D"
```

---

### More Examples

- `examples/ask_ollama.py` — minimal Ollama client example.
- `examples/lan-lmstudio.http` — OpenAI-style HTTP request for LM Studio.
- `examples/lan-ollama.http` — Ollama chat HTTP request.


## Troubleshooting (LAN)

- Windows IP: run `ipconfig` on the host, use the IPv4 address (e.g., `192.168.1.7`).
- Firewall: allow inbound TCP on port `1234` (LM Studio) or `11434` (Ollama).
- IP changes: laptops often change from `.6` to `.7`; update your `OPENAI_BASE_URL`/`OLLAMA_BASE_URL`.
- Verify endpoints from client:
  - LM Studio: `curl http://<WIN-IP>:1234/v1/models`
  - Ollama: `curl http://<WIN-IP>:11434/api/tags`
- Env helpers: `source ./env.lmstudio.sh` or `source ./env.ollama.sh` to switch quickly.

---

## Testing

Run the tests (no network or API keys needed):

```bash
poetry install --all-extras
poetry run pytest
```

Notes:
- LLM calls are faked; Chroma tests use a real on-disk database in a temporary folder.
- Tests ignore your `.env`, so local keys never reach them.
- CI runs the suite on Python 3.11 to 3.14 and audits every dependency for known vulnerabilities weekly.

---

## Developers

For local development, see CONTRIBUTING.md for full details.

- Setup: `poetry install --all-extras` (or `pip install -e ".[api,dev]"`)
- Environment: copy `env.example` to `.env` and set keys
- CLI: `poetry run ragfuse --help`
- API: `poetry run ragfuse-api` then visit `http://127.0.0.1:8000/docs`
- Tests: `poetry run pytest`
- Sanity: `poetry run python scripts/verify_requirements.py`

---

## Configuration

RAGFuse config precedence is:

1. Python `dict` overrides
2. YAML
3. Environment variables

Common vars:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key for OpenAI (when `llm.provider=openai`) |
| `RAGFUSE_LLM_PROVIDER` | e.g., `openai` |
| `RAGFUSE_LLM_MODEL` | e.g., `gpt-4o` |
| `RAGFUSE_LLM_API_BASE_URL` | Base URL for OpenAI-compatible servers: LM Studio, vLLM, or hosted APIs such as Groq, Together and OpenRouter ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/llm-openai-compatible.md)) |
| **Claude (Anthropic)** | [setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/llm-anthropic.md) |
| `RAGFUSE_LLM_PROVIDER` | `anthropic` |
| `ANTHROPIC_API_KEY` | Claude Console key (or `RAGFUSE_LLM_API_KEY_ANTHROPIC`, or sign in with `ant auth login`) |
| `RAGFUSE_LLM_MODEL` | default `claude-opus-5-5` |
| **Gemini (Google)** | [setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/llm-gemini.md) |
| `RAGFUSE_LLM_PROVIDER` | `gemini` |
| `GEMINI_API_KEY` | Google AI Studio key (or `RAGFUSE_LLM_API_KEY_GEMINI`) |
| `RAGFUSE_LLM_MODEL` | default `gemini-3.8-flash` |
| `RAGFUSE_VECTOR_STORE_PROVIDER` | `chroma` \| `pinecone` \| `weaviate` \| `qdrant` |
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
| **Qdrant** | [setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/vector-qdrant.md) |
| `RAGFUSE_VECTOR_STORE_QDRANT_URL` | `http://localhost:6333` or a Qdrant Cloud URL. Unset: embedded mode |
| `RAGFUSE_VECTOR_STORE_QDRANT_API_KEY` | Qdrant Cloud API key |
| `RAGFUSE_VECTOR_STORE_QDRANT_PATH` | Embedded mode folder (default `./qdrant_db`) |
| `TOKENIZERS_PARALLELISM` | set `false` to silence HF tokenizers warning |

API security and limits:

| Variable | Meaning |
|---|---|
| `RAGFUSE_API_HOST` | Address to listen on (default `127.0.0.1`; `0.0.0.0` serves the network) |
| `RAGFUSE_API_PORT` | Port (default `8000`) |
| `RAGFUSE_API_AUTH_ENABLED` | Require API token on `/ingest`, `/query`, `/delete`, `/purge` |
| `RAGFUSE_API_AUTH_TOKEN` | Shared API token for `Authorization` or `X-API-Key` |
| `RAGFUSE_API_RATE_LIMIT_ENABLED` | Enable in-process rate limiting |
| `RAGFUSE_API_TRUST_PROXY_HEADERS` | Use `X-Forwarded-For` for rate limiting. Enable only behind a reverse proxy that sets it |
| `RAGFUSE_API_RATE_LIMIT_REQUESTS` | Allowed requests in the configured window |
| `RAGFUSE_API_RATE_LIMIT_WINDOW_SECONDS` | Rate-limit window length |
| `RAGFUSE_API_MAX_UPLOAD_SIZE_MB` | Per-file upload size limit |
| `RAGFUSE_API_MAX_UPLOAD_FILES` | Max files per ingest request |
| `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS` | Comma-separated upload allowlist (default `.txt,.pdf,.docx`; add `.png,.jpg,.jpeg` for images with the `ocr` extra) |

**YAML (optional):** pass it with `--config ragfuse.yaml` on any CLI command.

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

api:
  auth_enabled: true
  auth_token: change-me
  rate_limit_enabled: true
  rate_limit_requests: 60
  rate_limit_window_seconds: 60
  max_upload_size_mb: 10
  max_upload_files: 10
```

## Production Security

For internet-facing deployments, enable these at minimum:

1. `RAGFUSE_API_AUTH_ENABLED=true`
2. Set a strong `RAGFUSE_API_AUTH_TOKEN`
3. `RAGFUSE_API_RATE_LIMIT_ENABLED=true`, and `RAGFUSE_API_TRUST_PROXY_HEADERS=true` only if a reverse proxy sets `X-Forwarded-For`
4. Keep upload limits in place
5. Terminate TLS in your reverse proxy or hosting platform

To report a vulnerability, see [SECURITY.md](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/SECURITY.md).

`.env` is fine for local development. In production, prefer secrets injected as environment variables by Docker, Kubernetes, systemd, Railway, Render, or your cloud platform.

---

## Project Structure

```ragfuse/
  api/
    server.py                # FastAPI app
  embeddings/
    huggingface.py           # Embedding provider
  llms/
    openai_llm.py            # OpenAI provider (incl. LM Studio and hosted APIs via base URL)
    anthropic_llm.py         # Claude (Anthropic) provider
    gemini_llm.py            # Gemini (Google) provider
    prompting.py             # The cited prompt API providers share
    ollama_llm.py            # Ollama native provider
    hf_local_llm.py          # Local Hugging Face (transformers) provider
  providers/
    registry.py              # Creates providers from config
  retrievers/
    chroma.py                # Chroma vector store adapter
    pinecone_store.py        # Pinecone vector store adapter
    weaviate_store.py        # Weaviate vector store adapter
    qdrant_store.py          # Qdrant vector store adapter
  utils/
    processors.py            # Text, PDF, DOCX and image processors
    ocr.py                   # OCR for scanned pages and images (Docling)
  config.py                  # RAGConfig
  interfaces.py              # Provider ABCs
  models.py                  # Dataclasses & exceptions
  pipeline.py                # RAGPipeline
examples/
  pipeline_demo.py
  ask_ollama.py
  lan-lmstudio.http
  lan-ollama.http
docs/
  sample.txt
  providers/
    llm-lmstudio.md
    llm-ollama.md
  local-llms.md
  networking.md
```

---

### Metadata filters

You can restrict retrieval by metadata (e.g., source filename, chunk index).

**CLI**

```bash
# key=value (repeatable)
ragfuse ask "What is RAG?" --filter source=docs/sample.txt --filter chunk_index=0

# JSON
ragfuse ask "What is RAG?" --filter-json '{"source":"docs/sample.txt"}'
```


---

## Roadmap

- LLMs (APIs): Mistral, Cohere
- Chain templates
- Streaming responses: Add streaming support in OpenAI provider (with callbacks)
- Chroma optimization: Avoid double-embedding by delegating embedding fully to store

---

## License

MIT — see [LICENSE](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/LICENSE).
