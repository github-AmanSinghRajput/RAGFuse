# Local LLMs

RAGFuse can run fully local by pointing the LLM provider at a service on your LAN. Two supported paths:

- LM Studio as an OpenAI-compatible server (`/v1/chat/completions`)
- Ollama via its native REST API (`/api/chat`)

Switch between them by sourcing one of the helper env files in the repo root:

```
source ./env.lmstudio.sh   # OpenAI-compatible (LM Studio)
source ./env.ollama.sh     # Ollama native API
```

See detailed setup guides:

- docs/providers/llm-lmstudio.md
- docs/providers/llm-ollama.md

For LAN and firewall tips, see docs/networking.md.

