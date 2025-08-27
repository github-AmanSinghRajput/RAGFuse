# Examples

This folder contains small examples for local and LAN setups.

## Files
- pipeline_demo.py — ingest/query using the pipeline
- ask_ollama.py — call Ollama directly via OllamaLLM
- lan-ollama.http — HTTP calls to a remote Ollama host (LAN)
- lan-lmstudio.http — HTTP calls to a remote LM Studio host (LAN)

## Quickstart
```
# LM Studio (OpenAI-compatible)
source ./env.lmstudio.sh
poetry run ragfuse ingest docs/sample.txt --collection demo-v1 --persist-dir ./chroma_db
poetry run ragfuse ask "What is RAG?" --collection demo-v1 --persist-dir ./chroma_db

# Ollama (native)
source ./env.ollama.sh
poetry run python examples/ask_ollama.py
```
