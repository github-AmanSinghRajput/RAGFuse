# Ollama (native API)

Ollama runs models locally and exposes a native REST API. RAGFuse talks to it via the `OllamaLLM` provider.

## Steps

1) Install Ollama.
2) Allow LAN access and start the server:

```
setx OLLAMA_HOST "0.0.0.0:11434"
ollama serve
```

3) Pull a model:

```
ollama pull qwen2.5:7b-instruct
```

4) Verify on the host and client:

```
# host
curl http://localhost:11434/api/tags

# client
curl http://<WIN-IP>:11434/api/tags
```

## Environment

```
RAGFUSE_LLM_PROVIDER=ollama
RAGFUSE_LLM_MODEL=qwen2.5:7b-instruct
OLLAMA_BASE_URL=http://192.168.1.7:11434
```

You can source `./env.ollama.sh` to set these quickly.

Note: `OLLAMA_HOST` configures the server bind address on the host; RAGFuse as a client uses `OLLAMA_BASE_URL` to reach that server over LAN.

## Test chat

```
curl -s http://192.168.1.7:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:7b-instruct","messages":[{"role":"user","content":"hello"}],"stream":false}'
```

If you get a response, your client can reach Ollama over LAN.
