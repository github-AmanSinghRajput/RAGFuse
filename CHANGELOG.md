# Changelog

All notable changes to this project will be documented here.

## [1.0.0] - 2026-12-17

First release on PyPI, as `ragfuse-ai` (`pip install ragfuse-ai`). The import name stays `ragfuse`.

### Added
- Core pipeline: `RAGPipeline` with document ingestion and `ask()` QA flow; environment-driven config.
- CLI: `ragfuse ingest`, `ragfuse ask`, and `ragfuse serve` with `--collection`, `--persist-dir`, `--filter/--filter-json`, and `--hybrid` flags.
- REST API: FastAPI server with `/health`, `/ingest`, `/query`, `/delete`, `/purge` and Swagger UI.
- Embeddings: Hugging Face sentence-transformers (default `all-MiniLM-L6-v2`).
- Vector stores:
  - Chroma: local dev with `persist_directory` support.
  - Pinecone: adapter with filters and namespace handling.
  - Weaviate: BYO vectors, auto schema creation, hybrid search (BM25+vector via `.with_hybrid`), metadata filters, `purge_all`, collection stats.
- LLM providers:
  - OpenAI provider with optional base URL override for OpenAI-compatible servers.
  - LM Studio support via `RAGFUSE_LLM_API_BASE_URL` (OpenAI-compatible `/v1/chat/completions`).
  - Ollama provider (`ragfuse/llms/ollama_llm.py`) using native REST `/api/chat` with basic usage metrics.
  - Local Hugging Face models through `transformers` on CPU, CUDA or Apple Silicon.
- Ingestion: TXT, PDF, and DOCX processors with configurable chunking.
- Metadata filters: Apply filters in CLI and API (key=value or JSON).
- Examples: `examples/pipeline_demo.py`, `examples/ask_ollama.py`, `examples/lan-lmstudio.http`, `examples/lan-ollama.http`.
- Docs: `docs/local-llms.md`, `docs/providers/llm-lmstudio.md`, `docs/providers/llm-ollama.md`, `docs/networking.md`; updated design diagrams; README quickstarts and troubleshooting.
- Env helpers: `env.lmstudio.sh`, `env.ollama.sh` for quick provider switching.
- Tests: offline suite (no API keys) covering the pipeline, CLI, REST API security and a real Chroma database; CI on Python 3.11–3.14 with a weekly dependency audit.

### Security
- Upgraded every dependency past its published advisories (35 vulnerable packages in the previous lock, among them pypdf, pillow, aiohttp, starlette, python-multipart, torch, transformers, langchain-core and urllib3). Dropped unused `langchain`, `langchain-community`, `langchain-openai` and `reportlab`.
- REST API: callers can no longer choose a directory on the server (`persist_dir` must match the server's own setting).
- REST API: `X-Forwarded-For` is ignored unless `RAGFUSE_API_TRUST_PROXY_HEADERS=true`, so callers can't dodge the rate limit with fake addresses; idle clients are dropped from the rate-limit table.
- REST API: listens on `127.0.0.1` by default and warns when reachable from the network without auth.
- REST API: collection names are limited to letters, numbers, `-` and `_`; `top_k` to 1–50.
- REST API: auth and rate limits are checked before any caller-supplied setting is used.
- REST API: failed token guesses count toward the rate limit.

### Changed
- Requires Python 3.11+ (3.10 reached end of life in October 2026). Tested on 3.11–3.14.
- Optional extras: `api`, `pinecone`, `weaviate`, `hf-local`. A plain install no longer pulls Pinecone, Weaviate or FastAPI.
- Pinecone uses the current `pinecone` package (the old `pinecone-client` is deprecated).
- Config precedence now follows `dict overrides > YAML > environment variables`.
- API now supports `POST /query` as the primary query contract while keeping `GET /query` for compatibility.
- Provider registry: Added `ollama` selection; improved base URL resolution for Ollama (`OLLAMA_BASE_URL` or config fallback).
- Weaviate store: Normalized scoring (higher is better), added hybrid `score` handling, and improved `where` filter builder.

### Fixed
- The API server failed to start on current FastAPI releases.
- `ragfuse purge` and `/purge` failed on Chroma.
- `ragfuse delete` and `ragfuse purge` crashed when given `--persist-dir`.
- Local Hugging Face models failed on GPUs (the model was placed twice).
- `.env` is read from the folder you run RAGFuse in, not from next to the installed package.
- Ingesting a long string as inline text crashed on Python 3.11/3.12.
- The OpenAI provider could return the placeholder answer "OK" instead of an error.
- Answers reported `openai` as the provider whatever LLM was configured.
- API answers listed temporary upload paths as sources instead of the uploaded file names.
- Importing the Ollama provider required `sympy`.
- Missing `serve` CLI command for starting the API server.
- Invalid query filter JSON now returns a clear `400` response path.
- Minor fixes and polish across providers and documentation.
