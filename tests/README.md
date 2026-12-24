# Tests

```bash
poetry run pytest          # or: pytest, after pip install -e ".[api,dev]"
```

No network or API keys are needed, and your `.env` is ignored (see `conftest.py`).

| File | Covers |
|---|---|
| `test_api_security.py` | REST API through the real FastAPI app: folder and collection rules, `top_k` limits, rate limiting and `X-Forwarded-For`, upload names, requests from other websites |
| `test_api_server.py` | Endpoint handlers, auth, upload checks |
| `test_api_streaming.py` | `POST /query/stream` and `rerank`, over a real connection too |
| `test_chroma_integration.py` | `ChromaStore` against a real on-disk Chroma database |
| `test_chroma_store.py` | `ChromaStore` wiring with a fake backend |
| `test_cli.py` | `ask`, `delete` and `purge` commands |
| `test_config.py` | Config precedence (dict > YAML > env) |
| `test_hf_local_llm.py` | Local Hugging Face provider on CPU, CUDA and Apple Silicon (faked torch/transformers) |
| `test_ollama_llm.py` | Ollama request and response mapping |
| `test_openai_llm.py` | OpenAI prompt assembly, base URL, no invented answers |
| `test_packaging.py` | Installs without extras, `.env` lookup, safe API defaults |
| `test_pgvector_store.py` | `PgVectorStore`; most of it needs a server (`RAGFUSE_TEST_PGVECTOR_URL`) |
| `test_pipeline.py` | Ingest and ask flow, long inline text, source names, replacing an edited file |
| `test_reranker.py` | Reranking order, settings, and when the model loads |
| `test_store_contract.py` | The same filters and file replacement on every store; add a server with `RAGFUSE_TEST_WEAVIATE_URL` or `RAGFUSE_TEST_PGVECTOR_URL` |
| `test_streaming.py` | `ask_stream()`: order, errors halfway, closing early |
| `test_streaming_providers.py` | Each LLM provider's real SDK against a local server that streams |
