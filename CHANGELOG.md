# Changelog

All notable changes to this project will be documented here.

## [1.0.0] - 2026-03-15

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
- Ingestion: TXT, PDF, and DOCX processors with configurable chunking.
- Metadata filters: Apply filters in CLI and API (key=value or JSON).
- Examples: `examples/pipeline_demo.py`, `examples/ask_ollama.py`, `examples/lan-lmstudio.http`, `examples/lan-ollama.http`.
- Docs: `docs/local-llms.md`, `docs/providers/llm-lmstudio.md`, `docs/providers/llm-ollama.md`, `docs/networking.md`; updated design diagrams; README quickstarts and troubleshooting.
- Env helpers: `env.lmstudio.sh`, `env.ollama.sh` for quick provider switching.
- Tests: offline-friendly stubs for OpenAI LLM and Chroma store.

### Changed
- Config precedence now follows `dict overrides > YAML > environment variables`.
- API now supports `POST /query` as the primary query contract while keeping `GET /query` for compatibility.
- Provider registry: Added `ollama` selection; improved base URL resolution for Ollama (`OLLAMA_BASE_URL` or config fallback).
- Weaviate store: Normalized scoring (higher is better), added hybrid `score` handling, and improved `where` filter builder.

### Fixed
- Missing `serve` CLI command for starting the API server.
- Invalid query filter JSON now returns a clear `400` response path.
- Minor fixes and polish across providers and documentation.
