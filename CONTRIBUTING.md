# Contributing to RAGFuse

Thanks for your interest in improving RAGFuse! 🎉  
This guide helps you set up the project locally, run examples, and submit changes.

---

## Table of Contents
- [Code of Conduct](#code-of-conduct)
- [Project Setup](#project-setup)
- [Running the Examples](#running-the-examples)
- [CLI & API](#cli--api)
- [Testing](#testing)
- [Commit Messages](#commit-messages)
- [Pull Request Checklist](#pull-request-checklist)
- [Style & Tooling](#style--tooling)
- [Roadmap](#roadmap)

---

## Code of Conduct
Be kind, be respectful, and help each other learn. We’re building a welcoming community.

---

## Project Setup

### Requirements
- Python 3.11.5+
- [Poetry](https://python-poetry.org/) (or plain pip)

### Clone & Install
```bash
git clone https://github.com/github-AmanSinghRajput/RAGFuse.git
cd RAGFuse

# Everything: API server, Pinecone, Weaviate, local HF models, test tools
poetry install --all-extras

# Or with pip
pip install -e ".[api,dev]"
```

### Environment
Create a `.env` from the example and set your keys:
```bash
cp env.example .env
# edit .env and set OPENAI_API_KEY, etc.
```

---

## Running the Examples

```bash
# ingest the sample doc via Python script
poetry run python examples/pipeline_demo.py
```

Or use the CLI (recommended):
```bash
poetry run ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db
poetry run ragfuse ask "What is RAG?" --collection demo-v1 --persist-dir ./chroma_db
```

---

## CLI & API

### CLI
RAGFuse exposes a `ragfuse` command:
```bash
poetry run ragfuse --help
poetry run ragfuse ingest --help
poetry run ragfuse ask --help
```

### API
Start the FastAPI server:
```bash
poetry run ragfuse-api
# Swagger UI: http://localhost:8000/docs
```

Ingest and query:
```bash
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "files=@docs/sample.txt" \
  -F "collection=demo-v1" \
  -F "persist_dir=./chroma_db"

curl "http://127.0.0.1:8000/query?question=What%20is%20RAG%3F&top_k=3&collection=demo-v1&persist_dir=./chroma_db"

# metadata filter (URL-encoded JSON)
curl "http://127.0.0.1:8000/query?question=What%20is%20RAG%3F&filters=%7B%5C"source%5C":%20%5C"docs/sample.txt%5C"%7D"
```

---

## Testing

We use `pytest`. Tests need no network and no API keys; they ignore your `.env`.

```bash
poetry run pytest
```

### Provider tests (no real network)

- CI should not call external services. Use stubs/mocks for LLMs and vector stores.
- See `tests/test_openai_llm.py` for the pattern: build the real provider, then swap its client for a fake.
- Never replace a module in `sys.modules` at import time; use `monkeypatch` inside the test so other tests see the real library.
- When adding a new LLM provider, ensure it implements `LLMProvider.generate_response(...)` and add a minimal test mirroring the OpenAI test (no HTTP calls).
- For stores, prefer lightweight fakes over live backends; end-to-end coverage with real services can live in separate, manual scripts.

### Local Test Matrix

The suite covers Chroma with a real on-disk database. Pinecone and Weaviate need live services,
so check them by hand with the manual steps below.

If you add a provider or API surface, add tests covering the new code paths.

### Manual sanity checks
- Chroma local dev: Ingest `docs/sample.txt` with `--persist-dir ./chroma_db`, then ask with/without `--filter`.
- Weaviate hybrid: Set Weaviate URL/key, ingest, then query with `--hybrid`.
- Pinecone namespace purge: Ingest into named `--collection`, then `ragfuse purge --yes` and re-query.

---

## Commit Messages

Use concise, conventional messages. Examples:
- `feat(cli): add --collection flag to ingest/ask`
- `fix(api): handle empty upload in /ingest`
- `refactor(pipeline): batch embeddings with tqdm`
- `docs(readme): add REST examples`

---

## Pull Request Checklist

- [ ] The code compiles and `poetry run pytest` passes
- [ ] New code has type hints and docstrings
- [ ] README and examples updated if behavior changed
- [ ] Provider docs updated if adding a new LLM/vector store (see `docs/providers/*`)
- [ ] No secrets committed (check `.env`, API keys, etc.)

---

## Style & Tooling

- Python style: `black` + `isort` (coming soon via pre-commit)
- Typing: `mypy` (gradually)
- Linting: `ruff` (optional)

---

## Roadmap

- LLMs (APIs): Anthropic, Gemini, Mistral, Groq, Cohere
- Local LLMs: HF Transformers (local), Ollama / vLLM
- Chain templates and multi-step workflows
- Dedupe-on-ingest, metadata filters

---

## Adding a new LLM provider

1) Implement `ragfuse.interfaces.LLMProvider` (see `ragfuse/llms/ollama_llm.py` for a minimal HTTP client provider).
2) Wire it in `ragfuse/providers/registry.py` using a provider key (e.g., `RAGFUSE_LLM_PROVIDER=yourprovider`).
3) Add environment docs under `docs/providers/llm-<name>.md` and link from `docs/local-llms.md` if LAN-friendly.
4) Add a unit test similar to `tests/test_openai_llm.py` that exercises `generate()` / `generate_response()` with mocks.
