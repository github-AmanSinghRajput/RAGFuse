# RAGFuse

[![PyPI](https://img.shields.io/pypi/v/ragfuse-ai)](https://pypi.org/project/ragfuse-ai/)
[![Python](https://img.shields.io/pypi/pyversions/ragfuse-ai)](https://pypi.org/project/ragfuse-ai/)
[![CI](https://github.com/github-AmanSinghRajput/RAGFuse/actions/workflows/ci.yml/badge.svg)](https://github.com/github-AmanSinghRajput/RAGFuse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/LICENSE)

**OCR, search and AI answers in one Python toolkit.**

RAGFuse reads your files, scans and photos included, finds the passages that matter, and writes answers that
name their source. Every part is a setting: five vector databases and six LLM options, from hosted APIs to
models that run entirely on your machine.

![A scanned service record on the left, and the table RAGFuse read from it on the right](https://raw.githubusercontent.com/github-AmanSinghRajput/RAGFuse/main/docs/assets/scan-to-text.png)

```bash
pip install "ragfuse-ai[ocr]"        # or plain ragfuse-ai if you have no scans or images
ragfuse ingest boiler-scan.pdf receipt.jpg handbook.docx prices.xlsx
ragfuse ask "How long is the fan guaranteed?"
```

**Website:** [github-amansinghrajput.github.io/RAGFuse](https://github-amansinghrajput.github.io/RAGFuse/)  
**Made by:** [Aman Singh Rajput](https://asrajput.com)  
**New in 1.4:** answers that name the page, and on a scan the exact spot; PowerPoint, Excel and web pages; `ragfuse read` and `ragfuse search`, which need no LLM and no key. See the [changelog](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/CHANGELOG.md).

---

## What it does

**Reads your files**
- PDF, Word, PowerPoint, Excel, web pages, Markdown and text files, plus scanned PDFs, PNG and JPEG with the `ocr` extra.
- OCR runs on your machine and keeps headings, tables and reading order. It installs with pip and downloads its models once, about 1 GB ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md)).
- `ragfuse read` prints the text of any of these, with no LLM, database or key.
- Ingest an edited file again and its old passages are replaced.

**Finds the right passage**
- Search by meaning on every database, and blend in keywords on PostgreSQL and Weaviate with one dial ([Hybrid search](#hybrid-search)).
- One filter language that works the same on every database ([Filtering](#filtering)).
- Optional reranking with a small local model ([Reranking](#reranking)).
- `ragfuse search` shows the passages without asking an LLM.

**Answers with sources**
- Every answer comes with the passages it was built from, the files they are in, and the page, slide or sheet. On a scan, you also get the spot on the page ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md#where-on-the-page-a-passage-came-from)).
- Read the answer while it is written, in the terminal, in Python and over the REST API ([Streaming](#streaming)).

**Fits what you already run**
- Databases: Chroma, Pinecone, Weaviate, Qdrant and PostgreSQL (pgvector).
- LLMs: OpenAI, Claude, Gemini, Ollama, LM Studio and local Hugging Face models, plus any OpenAI-compatible API.
- Switch with an environment variable, YAML or Python. Your code stays the same.
- Use it from the command line, from Python, or as a REST API with a token, rate limits and upload checks.
- Run it in the cloud, across your own network, or fully offline.

In short, it is retrieval-augmented generation (RAG) with the reading step included.

---

## Install

Python 3.11.5 or newer.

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
| `pgvector` | PostgreSQL with the pgvector extension ([setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/vector-pgvector.md)) | `pip install "ragfuse-ai[pgvector]"` |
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

Reading and searching need no LLM and no API key:

```bash
# Print the text of a file. Scans and photos too, with the ocr extra
ragfuse read contract-scan.pdf
ragfuse read contract-scan.pdf --out contract.md

# Find the passages that fit a question, and see which file and page they are on
ragfuse ingest contract-scan.pdf
ragfuse search "When does the contract end?"
```

For written answers, set up an LLM first:

```bash
# Ingest a file into the default collection
ragfuse ingest docs/sample.txt

# Scanned PDFs and images work the same way with the ocr extra
ragfuse ingest contract-scan.pdf receipt.jpg

# Edited the file? Ingest it again: new passages are added, and ones no longer in it are removed.

# Or specify collection / persist-dir (recommended to isolate runs)
ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db

# Ask a question
ragfuse ask "What is RAG?" --collection demo-v1 --persist-dir ./chroma_db

# Hybrid search on PostgreSQL and Weaviate: 0 = keywords only, 1 = meaning only
ragfuse ask "What is RAG?" --alpha 0.5

# Only search some files
ragfuse ask "What is RAG?" --filter source=docs/sample.txt

# Let a local model pick the best passages from a wider search
ragfuse ask "What is RAG?" --rerank

# Start the REST API server
ragfuse serve
```

`ragfuse search` takes the same options as `ragfuse ask`. Add `--json` to use the passages in a script.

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
- Optional, for other tooling: `OPENAI_BASE_URL=http://<WIN-IP>:1234/v1`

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
  - Returns: `{ "status": "ok", "version": "1.4.0" }`
- `POST /ingest`  
  - Form fields:  
    - `files`: one or more `.txt` / `.md` / `.pdf` / `.docx` / `.pptx` / `.xlsx` / `.html` uploads (sources are recorded under the uploaded file name, and a file with the same name replaces the earlier one). To accept `.png` / `.jpg` / `.jpeg`, add them to `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS` and install the `ocr` extra ([guide](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md))  
    - `collection` (optional): collection/bucket name  
    - `persist_dir` (optional): must match the server's configured Chroma directory
- `POST /query`
  - JSON body:
    - `question`: your question (string, required)
    - `top_k`: number of chunks to retrieve (int, 1–50, default 3)
    - `hybrid`: enable hybrid search (bool, default false; PostgreSQL and Weaviate)
    - `alpha` (optional): hybrid balance from 0 (keywords) to 1 (meaning); giving it turns hybrid on
    - `collection` (optional)
    - `persist_dir` (optional): must match the server's configured Chroma directory
    - `filters` (optional): a filter in the [shared filter language](#filtering), e.g. `{"source": "docs/sample.txt"}`
    - `rerank` (optional): turn [reranking](#reranking) on or off for this question (bool, default: the server's setting)
  - Returns `answer`, `sources` (the file names) and `passages`: the file, its page, slide or sheet and, on scans, the [spots on the page](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/ocr.md#where-on-the-page-a-passage-came-from) of each passage
- `POST /query/stream`
  - The same JSON body as `POST /query`. The answer arrives as [Server-Sent Events](#streaming) while it is written.
- `GET /query`
  - Query params for compatibility:
    - `question`: your question (string, required)  
    - `top_k`: number of chunks to retrieve (int, 1–50, default 3)  
    - `hybrid`: enable hybrid search (bool, default false; PostgreSQL and Weaviate)
    - `alpha` (optional): hybrid balance from 0 to 1
    - `collection` (optional)  
    - `persist_dir` (optional): must match the server's configured Chroma directory  
    - `filters` (optional): the same filter as JSON, URL-encoded
    - `rerank` (optional): `true` or `false`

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

# Query with hybrid search and a filter (GET compatibility path)
curl -G "http://127.0.0.1:8000/query" \
  --data-urlencode "question=What is RAG?" \
  --data-urlencode "alpha=0.5" \
  --data-urlencode 'filters={"source": "docs/sample.txt"}'
```

A filter RAGFuse can't read gets HTTP 400 with the reason; an `alpha` outside 0 to 1 gets 422.

---

## Streaming

`ragfuse ask` prints the answer as the LLM writes it. In Python, `ask_stream()` takes the same arguments as `ask()`:

```python
for item in pipe.ask_stream("What is RAG?"):
    if isinstance(item, str):
        print(item, end="", flush=True)  # the next piece of the answer
    else:
        response = item                  # last: the same RAGResponse as ask()

print([s.metadata.get("source") for s in response.sources])
```

Over the REST API, `POST /query/stream` answers with Server-Sent Events:

```bash
curl -N -X POST "http://127.0.0.1:8000/query/stream" \
  -H "Content-Type: application/json" -d '{"question":"What is RAG?"}'
```

```
event: text
data: {"text": "RAG stands for "}

event: text
data: {"text": "retrieval-augmented generation [Doc 1]."}

event: done
data: {"answer": "RAG stands for retrieval-augmented generation [Doc 1].", "sources": ["docs/sample.txt"], "passages": [{"source": "docs/sample.txt"}]}
```

- It works with every LLM provider, including local ones.
- An answer that breaks off halfway is always reported: an `LLMError` in Python, exit code 1 in the CLI, and an
  `error` event in the API.
- If the reader stops early, RAGFuse closes the connection to the LLM too.

---

## Filtering

Restrict retrieval by metadata: the file a chunk came from (`source`), its page, slide or sheet (`page`), its position
(`chunk_index`), or any simple field you attach. The same filter works on every vector store.

| Operator | Meaning | Example |
|---|---|---|
| plain value | equals | `{"source": "a.txt"}` |
| `$eq`, `$ne` | equals, not equal | `{"source": {"$ne": "a.txt"}}` |
| `$gt`, `$gte`, `$lt`, `$lte` | compare numbers | `{"chunk_index": {"$lt": 3}}` |
| `$in`, `$nin` | in, or not in, a list | `{"source": {"$in": ["a.txt", "b.txt"]}}` |
| `$and`, `$or` | combine filters (they nest) | `{"$or": [{"source": "a.txt"}, {"chunk_index": 0}]}` |

Several keys at the top level mean AND. A chunk without the field counts as "not equal". Filters written for 1.0 still work.

```bash
# CLI: key=value pairs (repeat for AND), or JSON
ragfuse ask "What is RAG?" --filter source=docs/sample.txt --filter chunk_index=0
ragfuse ask "What is RAG?" --filter-json '{"$and": [{"source": {"$in": ["a.txt", "b.txt"]}}, {"chunk_index": {"$gt": 2}}]}'
```

```python
resp = pipe.ask("What is RAG?", filters={"source": {"$in": ["a.txt", "b.txt"]}})
```

```bash
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "filters": {"chunk_index": {"$lt": 3}}}'
```

A filter RAGFuse can't read stops with a clear message: exit code 2 in the CLI, HTTP 400 in the API.

---

## Hybrid search

On PostgreSQL and Weaviate, RAGFuse can blend keyword search with search by meaning. `alpha` sets the balance:
0 is keywords only, 1 is meaning only, and 0.5 weighs them equally. Keywords help with exact terms such as
product codes and names; meaning helps when the question uses different words from the document.

```bash
ragfuse ask "refund window for order 4127" --alpha 0.3   # lean on exact words
ragfuse ask "refund window for order 4127" --hybrid      # the default balance
```

```python
resp = pipe.ask("refund window for order 4127", alpha=0.3)
```

The REST API takes `alpha` on `POST` and `GET /query`.

- Giving `alpha` turns hybrid search on by itself. `--hybrid` alone uses
  `RAGFUSE_VECTOR_STORE_HYBRID_ALPHA` (default 0.5).
- Keyword matching looks at the chunk text.
- Chroma, Pinecone and Qdrant use vector search and ignore `hybrid` and `alpha`.

---

## Reranking

With reranking on, RAGFuse searches for four times as many passages as you asked for. A small model on your machine
reads each one together with the question, and the best ones go to the LLM. It works with every vector store and is
off by default.

```bash
ragfuse ask "What is RAG?" --rerank
```

```python
resp = pipe.ask("What is RAG?", rerank=True)
```

Set `RAGFUSE_RERANK_ENABLED=true` to turn it on for every question; `--no-rerank` or `rerank=False` skips it once.

**Try it on your own questions first.** How often the first passage was a right one, with the default models:

| Questions | Search only | With reranking |
|---|---|---|
| [SciFact](https://huggingface.co/datasets/BeIR/scifact): 300 scientific claims, 5,183 passages | 50% | 58% |
| [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus): 323 questions on food and health, 3,633 passages | 42% | 47% |
| Our own sample: 24 casual questions to a shop's help pages, 24 passages | 23 of 24 | 19 of 24 |

The default model, [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), learned from
English web searches, so it suits large collections and questions that say what they are about. It downloads once (91 MB)
and added about a tenth of a second per question on an Apple Silicon Mac. `RAGFUSE_RERANK_MODEL` takes any other
[sentence-transformers cross-encoder](https://huggingface.co/models?library=sentence-transformers&pipeline_tag=text-ranking).

---

## Weaviate

```bash
pip install "ragfuse-ai[weaviate]"
```

**Weaviate Cloud:**

```
RAGFUSE_VECTOR_STORE_PROVIDER=weaviate
RAGFUSE_VECTOR_STORE_WEAVIATE_URL=https://<cluster-id>.<region>.weaviate.cloud
RAGFUSE_VECTOR_STORE_WEAVIATE_API_KEY=<api-key>
```

**Self-hosted with Docker.** RAGFuse talks to Weaviate over HTTP and gRPC, so publish both ports:

```bash
docker run -d --name weaviate -p 8080:8080 -p 50051:50051 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e DEFAULT_VECTORIZER_MODULE=none \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  cr.weaviate.io/semitechnologies/weaviate:1.41.3
```

```
RAGFUSE_VECTOR_STORE_PROVIDER=weaviate
RAGFUSE_VECTOR_STORE_WEAVIATE_URL=http://localhost:8080
```

- If gRPC sits on another host or port (behind a proxy, for example), set
  `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_HOST` and `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_PORT` (default 50051).
  Weaviate Cloud needs neither.
- Each RAGFuse collection is a Weaviate collection named `RAGFuse_<collection>`. Dashes become underscores, so
  `team-a` and `team_a` can't both exist: the second one is refused with a message.
  Set `RAGFUSE_VECTOR_STORE_WEAVIATE_CLASS` to use one fixed collection name instead.
- RAGFuse brings its own embeddings, so Weaviate needs no vectorizer module.
- Weaviate lowercases the first letter of field names (`Author` is stored as `author`). Filters accept either spelling.

---

## Upgrading

**From 1.2 to 1.3:** run `pip install -U ragfuse-ai`, plus your extras.

- Ollama models now get the same instructions as every other LLM: answer from the documents, say so when they are not
  enough, and cite passages as `[Doc 1]`. Pass `system_prompt` to `ask()` for your own.
- Weaviate: number fields in new collections take whole numbers and decimals. Collections you already have keep their
  field types, so ingest into a new one if a field needs both.

**From 1.1 to 1.2:** run `pip install -U ragfuse-ai`, plus your extras.

- Ingesting a file replaces what was stored under the same source: the path as you typed it (in any spelling), or the
  name of an upload. If two folders share one collection, ingest files that have the same relative path, such as
  `README.md`, by their full path so they stay apart.
- Without an API token, the server now refuses requests that a browser sends from another website. Programs, the API's
  own page and apps on your machine work as before.
- `RAGFUSE_VECTOR_STORE_HYBRID_ALPHA` replaces `RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA`, which still works.

**From 1.0 to 1.1:**

- Run `pip install -U ragfuse-ai`, plus your extras (for example `pip install -U "ragfuse-ai[weaviate]"`). RAGFuse needs Python 3.11.5 or newer.
- Weaviate now runs on the v4 client. Self-hosted servers must expose the gRPC port (50051) as well as HTTP.
  Collections keep their names, so data ingested with 1.0 is still found.
- Weaviate collections created by 1.0 store `source` as words, so text filters on them match words rather than
  the exact value; RAGFuse logs a warning when that happens. Re-ingest into a new collection for exact matches.
- Chunks ingested with 1.0 have random IDs. Ingest the file again and 1.2 replaces them, extra copies included.
- If you build `WeaviateStore` yourself, its `class_name` argument is now `collection_name` (the old name still
  works, with a deprecation warning).
- `--alpha` (or `alpha` in the API and in `ask()`) now turns hybrid search on by itself.

---

### More Examples

- `examples/ask_ollama.py`: a minimal Ollama client example.
- `examples/lan-lmstudio.http`: an OpenAI-style HTTP request for LM Studio.
- `examples/lan-ollama.http`: an Ollama chat HTTP request.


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
| `RAGFUSE_VECTOR_STORE_PROVIDER` | `chroma` \| `pinecone` \| `weaviate` \| `qdrant` \| `pgvector` |
| `RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY` | Chroma persistence folder (e.g., `./chroma_db`) |
| `RAGFUSE_VECTOR_STORE_HYBRID_ALPHA` | Balance `--hybrid` uses: 0 = keywords, 1 = meaning (default 0.5) |
| `RAGFUSE_EMBEDDINGS_MODEL` | HF sentence-transformer model (default `all-MiniLM-L6-v2`) |
| `RAGFUSE_RERANK_ENABLED` | `true` turns [reranking](#reranking) on for every question (default `false`) |
| `RAGFUSE_RERANK_MODEL` | Cross-encoder that reranks (default `cross-encoder/ms-marco-MiniLM-L6-v2`) |
| **Pinecone** | |
| `RAGFUSE_VECTOR_STORE_PINECONE_API_KEY` | `pcsk_...` |
| `RAGFUSE_VECTOR_STORE_PINECONE_INDEX` | `your-index` |
| `RAGFUSE_VECTOR_STORE_PINECONE_NAMESPACE` | `default` (or team/project) |
| `RAGFUSE_VECTOR_STORE_PINECONE_ENVIRONMENT` | `us-east-1` (or your region) |
| **Weaviate** | |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_URL` | `https://<cluster-id>.<region>.weaviate.cloud` or `http://localhost:8080` |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_API_KEY` | Weaviate Cloud API key |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_CLASS` | Optional: one fixed collection name instead of `RAGFuse_<collection>` |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_HOST` | Optional: gRPC host, when it differs from the URL's host |
| `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_PORT` | Optional: gRPC port (default 50051) |
| **Qdrant** | [setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/vector-qdrant.md) |
| `RAGFUSE_VECTOR_STORE_QDRANT_URL` | `http://localhost:6333` or a Qdrant Cloud URL. Unset: embedded mode |
| `RAGFUSE_VECTOR_STORE_QDRANT_API_KEY` | Qdrant Cloud API key |
| `RAGFUSE_VECTOR_STORE_QDRANT_PATH` | Embedded mode folder (default `./qdrant_db`) |
| **PostgreSQL (pgvector)** | [setup](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/docs/providers/vector-pgvector.md) |
| `RAGFUSE_VECTOR_STORE_PGVECTOR_URL` | `postgresql://user:password@host:5432/database` |
| `TOKENIZERS_PARALLELISM` | set `false` to silence HF tokenizers warning |

API security and limits:

| Variable | Meaning |
|---|---|
| `RAGFUSE_API_HOST` | Address to listen on (default `127.0.0.1`; `0.0.0.0` serves the network) |
| `RAGFUSE_API_PORT` | Port (default `8000`) |
| `RAGFUSE_API_AUTH_ENABLED` | Require API token on `/ingest`, `/query`, `/query/stream`, `/delete`, `/purge` |
| `RAGFUSE_API_AUTH_TOKEN` | Shared API token for `Authorization` or `X-API-Key` |
| `RAGFUSE_API_RATE_LIMIT_ENABLED` | Enable in-process rate limiting |
| `RAGFUSE_API_TRUST_PROXY_HEADERS` | Use `X-Forwarded-For` for rate limiting. Enable only behind a reverse proxy that sets it |
| `RAGFUSE_API_RATE_LIMIT_REQUESTS` | Allowed requests in the configured window |
| `RAGFUSE_API_RATE_LIMIT_WINDOW_SECONDS` | Rate-limit window length |
| `RAGFUSE_API_MAX_UPLOAD_SIZE_MB` | Per-file upload size limit |
| `RAGFUSE_API_MAX_UPLOAD_FILES` | Max files per ingest request |
| `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS` | Comma-separated upload allowlist (default `.txt,.md,.pdf,.docx,.html,.htm,.pptx,.xlsx`; add `.png,.jpg,.jpeg` for images with the `ocr` extra) |

**YAML (optional):** pass it with `--config ragfuse.yaml` on any CLI command.

```yaml
embeddings:
  provider: huggingface
  model: sentence-transformers/all-MiniLM-L6-v2

vector_store:
  provider: chroma
  collection: demo-v1
  persist_directory: ./chroma_db

rerank:
  enabled: false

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
  rerankers/
    huggingface.py           # Local cross-encoder that reorders passages
  retrievers/
    chroma.py                # Chroma vector store adapter
    pinecone_store.py        # Pinecone vector store adapter
    weaviate_store.py        # Weaviate vector store adapter
    qdrant_store.py          # Qdrant vector store adapter
    pgvector_store.py        # PostgreSQL (pgvector) adapter
  utils/
    processors.py            # Text, PDF, DOCX and image processors
    ocr.py                   # OCR for scanned pages and images (Docling)
  config.py                  # RAGConfig
  filters.py                 # The filter language every store shares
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
  ocr.md                     # OCR guide
  providers/                 # One setup page per provider
  local-llms.md
  networking.md
```

---

## Roadmap

- **Next:** Mistral and Cohere as LLMs, and letting Chroma embed directly instead of embedding twice.

Ideas and votes are welcome in [Discussions](https://github.com/github-AmanSinghRajput/RAGFuse/discussions/8).

---

## License

MIT. See [LICENSE](https://github.com/github-AmanSinghRajput/RAGFuse/blob/main/LICENSE).
