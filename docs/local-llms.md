# Local LLMs

RAGFuse can run fully offline: OCR, search and answers all on your own machines. For the answers, point the LLM provider at a service on this machine or your LAN. Two supported paths:

- LM Studio as an OpenAI-compatible server (`/v1/chat/completions`)
- Ollama via its native REST API (`/api/chat`)

A third path needs no server: `RAGFUSE_LLM_PROVIDER=huggingface_local` with `pip install "ragfuse-ai[hf-local]"`
runs a Hugging Face model inside RAGFuse. Pick the largest one your memory allows, such as
`Qwen/Qwen2.5-7B-Instruct`. A very small one, such as the 0.5B version, is handy for trying the setup but gets details wrong.

Switch between the first two by sourcing one of the helper env files in the repo root:

```
source ./env.lmstudio.sh   # OpenAI-compatible (LM Studio)
source ./env.ollama.sh     # Ollama native API
```

See detailed setup guides:

- docs/providers/llm-lmstudio.md
- docs/providers/llm-ollama.md

For LAN and firewall tips, see docs/networking.md.

