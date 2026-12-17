# RAGFuse 1.0 Release Checklist

## Automated

```bash
POETRY_VIRTUALENVS_IN_PROJECT=true poetry run pytest -q
poetry build
```

## Manual QA

1. CLI ingest with Chroma:
   `poetry run ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db`
2. CLI query with Chroma:
   `poetry run ragfuse ask "What is RAGFuse?" --collection demo-v1 --persist-dir ./chroma_db`
3. CLI serve:
   `poetry run ragfuse serve`
4. API health:
   `curl http://127.0.0.1:8000/health`
5. Protected deployment smoke:
   start server with `RAGFUSE_API_AUTH_ENABLED=true`, `RAGFUSE_API_AUTH_TOKEN=<token>`, `RAGFUSE_API_RATE_LIMIT_ENABLED=true`
6. API ingest:
   `curl -X POST "http://127.0.0.1:8000/ingest" -H "Authorization: Bearer <token>" -F "files=@docs/sample.txt" -F "collection=demo-v1" -F "persist_dir=./chroma_db"`
7. API query:
   `curl -X POST "http://127.0.0.1:8000/query" -H "Authorization: Bearer <token>" -H "Content-Type: application/json" -d '{"question":"What is RAGFuse?","top_k":3,"collection":"demo-v1","persist_dir":"./chroma_db"}'`
8. API delete:
   verify document deletion for known IDs
9. API purge:
   verify collection reset with `{ "confirm": true }`
10. Local LLM path:
   verify at least one of LM Studio or Ollama using the env helper scripts
11. Provider smoke tests:
   verify configured Pinecone and/or Weaviate environments if they are part of the release target

## PyPI Publish

```bash
poetry config pypi-token.pypi <token>
poetry publish
```

## Release Gate

Do not publish until:

- unit tests pass
- manual CLI flow passes
- manual API flow passes
- auth and rate-limiting behavior pass
- at least one LLM provider flow passes end to end
- README examples match actual behavior
