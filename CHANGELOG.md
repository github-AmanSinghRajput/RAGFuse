# Changelog

All notable changes to this project will be documented here.

## [Unreleased]

## [1.4.0] - 2026-12-30

### Added
- Passages from a PDF know their page. `ragfuse ask` lists sources as `boiler.pdf, page 2`, the LLM sees the page next to the file name, and `metadata["page"]` (with `metadata["last_page"]` when a passage runs on to a later page) works in filters on every vector store.
- Passages from scanned pages and images also know the spot they were read from: `metadata["spots"]` holds a page number and a box for each part, as fractions of the page, ready to draw over a picture of it.
- REST API: `POST /query`, `GET /query` and the last event of `POST /query/stream` return `passages`, with the file, page and spots of each one. `sources` is unchanged.
- PowerPoint files: titles, text, tables and notes of each slide, from top to bottom. Sources read `plan.pptx, slide 3`.
- Excel files: one table for each sheet, with the results of formulas. Every passage of a long sheet starts with its column names, so a row still says what its numbers mean. Sources read `parts.xlsx, sheet 2`, and `page` in a filter is the position of the slide or sheet.
- Web pages (`.html`, `.htm`): headings, lists and tables are kept; menus, scripts and link addresses are left out.
- `ragfuse read FILE` prints the text of any file RAGFuse can read, or saves it with `--out`. In Python: `from ragfuse.utils.processors import read_file`.
- `ragfuse search "question"` prints the passages that fit a question, with their file and page. It takes the options of `ragfuse ask`, and `--json` adds the spots.

### Changed
- Reading, storing and searching need no LLM and no API key. The LLM is set up when the first question is asked, so `ragfuse ingest`, `delete`, `purge` and `RAGPipeline()` start without `OPENAI_API_KEY`. `ragfuse ask` and `ragfuse serve` still say so at once when the key is missing.
- REST API: `.md`, `.html`, `.htm`, `.pptx` and `.xlsx` uploads are accepted by default, next to `.txt`, `.pdf` and `.docx`.
- A file that can't be read, such as a damaged or locked one, is always a `DocumentProcessingError` that names the file: a short message in the CLI and HTTP 400 in the API.

### Security
- REST API: a Word, PowerPoint or Excel upload that unpacks to more than 100 times the upload limit is refused with HTTP 413.

### Upgrading from 1.3
- Files you already stored get pages and spots when you ingest them again. HTML files were stored with their tags until now, so ingest those again too.
- To keep the server's upload list as it was, set `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS=.txt,.pdf,.docx`.
- `RAGConfig()` no longer raises when OpenAI is chosen and has no key. `ask()` and `ask_stream()` raise the same `ConfigurationError`, before they search.

## [1.3.1] - 2026-12-24

### Fixed
- Local Hugging Face models: a chat model was given plain text instead of its own chat format, so it kept writing until it reached the length limit ([#21](https://github.com/github-AmanSinghRajput/RAGFuse/issues/21)). It now gets its own format and the same prompt as the other LLMs, and stops when the answer is done. RAGFuse also no longer overrides the model's own repetition setting.

### Changed
- The README, the PyPI page and the guides describe everything RAGFuse does: OCR, search and answers.
- The README no longer says that sources and filters include the PDF page. RAGFuse records the file and the position of the passage in it.

## [1.3.0] - 2026-12-24

### Added
- Streaming answers with every LLM provider. `RAGPipeline.ask_stream()` yields the answer in pieces and ends with the same `RAGResponse` as `ask()`; `ragfuse ask` prints words as they arrive; `POST /query/stream` sends them as Server-Sent Events (`text`, then `done` or `error`). An answer that breaks off halfway is always an error, never a silent cut, and a reader who leaves closes the connection to the LLM.
- Reranking, off by default: search for four times as many passages, then keep the ones a local cross-encoder scores highest. `rerank=True` in `ask()`, `ask_stream()` and `get_similar_documents()`, `ragfuse ask --rerank`, `rerank` in the REST API, or `RAGFUSE_RERANK_ENABLED=true` for every question. Works with every vector store. `RAGFUSE_RERANK_MODEL` picks the model. The README has measurements, including a case where it made results worse.
- `LLMProvider.stream_response()` and `Reranker`, for providers you write yourself. An LLM provider without the first still works with `ask_stream()`: its answer arrives in one piece.

### Changed
- `ragfuse ask` shows an LLM failure as a short message with exit code 1 instead of a traceback.
- `RAGFUSE_LLM_STREAMING` and `ask(streaming=...)` are still accepted. They never did anything and still don't: use `ask_stream()`.

### Fixed
- Ollama: the model was not told to answer from the documents, and didn't see file names ([#19](https://github.com/github-AmanSinghRajput/RAGFuse/issues/19)). It now gets the same prompt as the other LLMs.
- Weaviate: a number field took its type from its first value, so after a whole number the decimals were left out ([#18](https://github.com/github-AmanSinghRajput/RAGFuse/issues/18)). Number fields made from now on take both, and whole numbers still come back whole.

### Upgrading from 1.2
- Weaviate collections you already have keep their field types. Ingest into a new collection if a field needs whole numbers and decimals.

## [1.2.1] - 2026-12-23

### Fixed
- Chroma: a filter that compares a whole-number field with a decimal, such as `{"year": {"$gte": 2020.5}}`, gives the same result as on the other stores ([#16](https://github.com/github-AmanSinghRajput/RAGFuse/issues/16)). Chroma 1.5.9 cuts `2020.5` down to `2020` first ([chroma-core/chroma#7491](https://github.com/chroma-core/chroma/issues/7491)), so chunks from 2020 were returned or left out by mistake.

## [1.2.0] - 2026-12-22

### Added
- PostgreSQL with pgvector as the vector store ([#9](https://github.com/github-AmanSinghRajput/RAGFuse/issues/9)): `RAGFUSE_VECTOR_STORE_PROVIDER=pgvector` and `RAGFUSE_VECTOR_STORE_PGVECTOR_URL`, installed with `pip install "ragfuse-ai[pgvector]"`. One table per collection, created on first use; the shared filter language over JSONB metadata; hybrid search with the same `alpha` dial as Weaviate, on PostgreSQL full-text search. Needs pgvector 0.8 or newer. See `docs/providers/vector-pgvector.md`.
- Ingesting an edited file again removes the passages that are no longer in it, on every store ([#13](https://github.com/github-AmanSinghRajput/RAGFuse/issues/13)). The report has a new `chunks_removed` count. `a.txt`, `./a.txt` and `/full/path/a.txt` count as one file. New passages are stored before old ones are deleted, so a failure loses nothing. Text given directly instead of a file is never replaced, and a PDF or image that yields no text keeps its earlier passages, with a warning.
- `VectorStore.delete_source(source, keep_ids)`, for stores you write yourself. A store without it keeps old passages, as before.
- `RAGFUSE_VECTOR_STORE_HYBRID_ALPHA`, the default hybrid balance for PostgreSQL and Weaviate. `RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA` still works when it is not set.

### Fixed
- Weaviate: a filter on a field no chunk has now works as on the other stores instead of returning nothing ([#10](https://github.com/github-AmanSinghRajput/RAGFuse/issues/10)). So does a filter that compares a field with another type, which was an error.
- Weaviate: `$nin` failed on servers older than 1.33 ([#11](https://github.com/github-AmanSinghRajput/RAGFuse/issues/11)).
- Weaviate: `team-a` and `team_a` shared one collection, and purging one emptied the other ([#12](https://github.com/github-AmanSinghRajput/RAGFuse/issues/12)). RAGFuse now records which name a collection was made for and refuses the other: exit code 2 in the CLI, HTTP 400 in the API. Collections made by 1.0 and 1.1 have no recorded name and open as before.
- Claude: a gateway set through `ANTHROPIC_BASE_URL` no longer receives a parameter only Anthropic's own API accepts, and answers longer than 21,333 tokens work ([#14](https://github.com/github-AmanSinghRajput/RAGFuse/issues/14)).
- Filters: Qdrant now matches `2` with a stored `2.0`, a list may mix whole and decimal numbers on Chroma and Weaviate, and NaN and Infinity are refused with a clear message.
- CLI: a missing key, a mistyped setting or a database that can't be reached is a short message (exit code 2) instead of a traceback.

### Security
- REST API: without a token, requests that a browser sends from another website are refused with HTTP 403. Until now a page you visited could add files to a RAGFuse server running on your machine, or spend its LLM credit, without being able to read the answers.
- REST API: a `persist_dir` sent by a caller is compared as text and never looked up on the server's disk (found by CodeQL).
- REST API: a token with non-ASCII characters is refused with 401; it caused a server error.
- CLI: error tracebacks never print local variables, which can hold API keys.

### Upgrading from 1.1
- A file replaces what was stored under the same source: its path as typed (in any spelling), or an upload's name. If two folders share one collection, ingest files with the same relative path, such as `README.md`, by their full path.

## [1.1.0] - 2026-12-22

### Added
- One filter language for every store: `$eq $ne $gt $gte $lt $lte $in $nin $and $or`, Mongo style. Several top-level keys mean AND. The 1.0 shapes (`{"source": "a.txt"}`, `{"source": {"in": [...]}}`) still work.
- Hybrid search balance: `alpha` (0 = keywords only, 1 = meaning only) in `RAGPipeline.ask(alpha=...)`, `ragfuse ask --alpha`, and the REST API (`alpha` on POST and GET `/query`). Giving `alpha` turns hybrid search on by itself; `--hybrid` alone uses the default balance, `RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA` (0.5). Stores without hybrid search (Chroma, Pinecone) ignore both, as in 1.0.
- Weaviate settings: `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_HOST`, `RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_PORT` (default 50051), `RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA`.
- Claude as the LLM ([#2](https://github.com/github-AmanSinghRajput/RAGFuse/issues/2)): `RAGFUSE_LLM_PROVIDER=anthropic`, installed with `pip install "ragfuse-ai[anthropic]"`. Uses the official `anthropic` SDK, defaults to `claude-opus-5-5` with 16000 output tokens, reads `ANTHROPIC_API_KEY`, `RAGFUSE_LLM_API_KEY_ANTHROPIC` or an `ant auth login` sign-in, reports refusals, and answers cut off before any text, as clear errors, and logs a warning when an answer is cut off partway. See `docs/providers/llm-anthropic.md`.
- Gemini as the LLM ([#3](https://github.com/github-AmanSinghRajput/RAGFuse/issues/3)): `RAGFUSE_LLM_PROVIDER=gemini`, installed with `pip install "ragfuse-ai[gemini]"`. Uses the official `google-genai` SDK, defaults to `gemini-3.8-flash` with 16000 output tokens, reads `GEMINI_API_KEY` or `RAGFUSE_LLM_API_KEY_GEMINI`, leaves thinking out of the answer, reports blocked questions, blocked answers and answers cut off before any text as clear errors, and logs a warning when an answer is cut off partway. See `docs/providers/llm-gemini.md`.
- A guide to hosted OpenAI-compatible APIs (Groq, Together, OpenRouter) through the `openai` provider and `RAGFUSE_LLM_API_BASE_URL` ([#4](https://github.com/github-AmanSinghRajput/RAGFuse/issues/4)): `docs/providers/llm-openai-compatible.md`. It says which setups we have run and which settings come from each service's docs.
- Qdrant vector store ([#7](https://github.com/github-AmanSinghRajput/RAGFuse/issues/7)): `RAGFUSE_VECTOR_STORE_PROVIDER=qdrant`, installed with `pip install "ragfuse-ai[qdrant]"`. Embedded in a local folder (`RAGFUSE_VECTOR_STORE_QDRANT_PATH`, default `./qdrant_db`) or on a server (`RAGFUSE_VECTOR_STORE_QDRANT_URL`, plus `RAGFUSE_VECTOR_STORE_QDRANT_API_KEY` for Qdrant Cloud). Supports every operator of the shared filter language, `ragfuse delete` and `ragfuse purge`. See `docs/providers/vector-qdrant.md`.
- OCR for scanned PDFs and images ([#6](https://github.com/github-AmanSinghRajput/RAGFuse/issues/6)), installed with `pip install "ragfuse-ai[ocr]"`. PDF pages without a text layer, and PNG and JPEG files, are read with Docling (layout, reading order and tables) and RapidOCR; typed pages keep the fast reader. Models download once from Hugging Face (about 1 GB) and are shared by every pipeline in a process. Without the extra, skipped scanned pages are named in a warning and images stop with the install command. The REST API accepts images when they are added to `RAGFUSE_API_ALLOWED_UPLOAD_EXTENSIONS` and checks their file signatures. See `docs/ocr.md`.
- `RAGPipeline` is a context manager (`with RAGPipeline(cfg) as pipe:`) and has `close()`.

### Changed
- Python 3.11.5 or newer is required (was 3.11). Earlier 3.11 patch releases would install a vulnerable `soupsieve` with the `ocr` extra.
- The package's homepage is now the project website, https://github-amansinghrajput.github.io/RAGFuse/.
- The README, which is also the PyPI page, has new sections on filtering, hybrid search, Weaviate setup and upgrading from 1.0.
- `ragfuse ingest` reports a file it cannot read in one line (exit code 1) instead of a traceback.
- Weaviate runs on the v4 client (`weaviate-client>=4.25,<5`), over HTTP plus gRPC. Weaviate Cloud and self-hosted servers both work. Every simple metadata field (text, numbers, booleans, lists of text) is now stored and filterable, not only `source` and `chunk_index`. Text filters match exact values. Hybrid keyword search looks at the chunk text only. Collection names are unchanged, so data ingested with 1.0 is still found.
- Invalid filters now fail with a clear message: exit code 2 in the CLI, HTTP 400 in the API.
- The CLI and API close the vector store after every command and request, and a pipeline whose LLM fails to start closes the store it opened (an embedded Qdrant folder stays usable).
- `env.example` leaves the model and answer length unset, so Claude and Gemini use their own defaults when you switch to them.

### Fixed
- Ingesting the same file twice no longer stores its chunks twice ([#5](https://github.com/github-AmanSinghRajput/RAGFuse/issues/5)). Each chunk gets a stable ID made from its source and its text, so every store overwrites instead of adding copies. Uploads through the API use the uploaded file name, so uploading the same file again adds nothing either. Passages you edit get new IDs, so after changing a file, purge and ingest again to drop the old versions.
- Two `--filter` flags (or a filter with two keys) failed on Chroma with "Expected where to have exactly one operator".
- Weaviate scores for the `dot` metric were reversed.

### Upgrading from 1.0
- Python 3.11.5 or newer is required.
- Weaviate users: run `pip install -U "ragfuse-ai[weaviate]"`, which upgrades `weaviate-client` to v4. Self-hosted servers must expose the gRPC port (50051) as well as the HTTP port.
- Weaviate collections created by 1.0 store `source` as words, so text filters on them match words rather than the exact value; RAGFuse logs a warning when that happens. Re-ingest into a new collection for exact matches.
- Chunks ingested with 1.0 have random IDs, so ingesting the same file again after upgrading adds one more copy. To clean up, run `ragfuse purge --yes` on the collection and ingest your files again.
- If you build `WeaviateStore` yourself, `class_name` is now `collection_name`. The old keyword still works, with a deprecation warning.
- Weaviate lowercases the first letter of metadata field names (`Author` is stored as `author`). Filters accept either spelling.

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
