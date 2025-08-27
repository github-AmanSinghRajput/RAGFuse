# LM Studio (OpenAI-compatible)

LM Studio can expose models over an OpenAI-compatible API, which RAGFuse can use via the existing OpenAI provider by setting `OPENAI_BASE_URL` to the LM Studio endpoint.

## Steps

1) Install LM Studio and download a GGUF model (e.g., Qwen2.5-7B-Instruct Q4_K_M).
2) Enable “Serve on Local Network”, choose port 1234.
3) Load the model and start the server.
4) Find the Windows host IP (see `docs/networking.md`).

Verify models endpoint:

```
http://<WIN-IP>:1234/v1/models
```

## Environment

Set `RAGFUSE_LLM_API_BASE_URL` (preferred) so RAGFuse passes it to the OpenAI-compatible provider:

```
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_MODEL=qwen2.5-7b-instruct
OPENAI_API_KEY=lm-studio
RAGFUSE_LLM_API_BASE_URL=http://192.168.1.7:1234/v1
# (Optional for other tooling):
# OPENAI_BASE_URL=http://192.168.1.7:1234/v1
```

You can source `./env.lmstudio.sh` to set these quickly (adjust to use `RAGFUSE_LLM_API_BASE_URL`).

## Test with curl

```
curl -s http://192.168.1.7:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-7b-instruct","messages":[{"role":"user","content":"ping"}]}'
```

If you get a response, your client can reach LM Studio over LAN.
