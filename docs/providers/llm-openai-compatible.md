# Hosted OpenAI-compatible APIs (Groq, Together, OpenRouter)

Many hosted services accept OpenAI's Chat Completions format. RAGFuse talks to them through its `openai` provider: no extra install and no code, just four settings.

## Settings

```ini
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_API_BASE_URL=<the service's base URL>
RAGFUSE_LLM_MODEL=<a chat model ID from that service>
OPENAI_API_KEY=<your key for that service>
```

`OPENAI_API_KEY` holds the service's key, not an OpenAI key. RAGFuse sends it as the bearer token to the base URL you set. Each request carries only `model`, `messages`, `temperature` and `max_tokens`.

## What we have tested

- The `openai` provider with a custom base URL, end to end (`ragfuse ingest`, then `ragfuse ask`), against a local server that speaks the Chat Completions format under a path prefix, the way Groq's API does.
- LM Studio on a local network: see [llm-lmstudio.md](llm-lmstudio.md).

We have not yet run RAGFuse against Groq, Together or OpenRouter themselves. The settings below come from each service's own documentation, as of December 2026. If you run one, please [open an issue](https://github.com/github-AmanSinghRajput/RAGFuse/issues) with what you saw, whether it worked or not.

## Groq

```ini
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_API_BASE_URL=https://api.groq.com/openai/v1
RAGFUSE_LLM_MODEL=llama-3.3-70b-versatile
OPENAI_API_KEY=<your Groq key>
```

- Keys: [console.groq.com/keys](https://console.groq.com/keys). Models: Groq's [model list](https://console.groq.com/docs/models); `openai/gpt-oss-120b` is another production model there.
- Groq rejects a few OpenAI fields (`logprobs`, `logit_bias`, per-message `name`). RAGFuse sends none of them.

## Together AI

```ini
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_API_BASE_URL=https://api.together.ai/v1
RAGFUSE_LLM_MODEL=MiniMaxAI/MiniMax-M3.1-Flash
OPENAI_API_KEY=<your Together key>
```

- Keys: your project's API keys page in Together's settings. Models: Together's [serverless model list](https://docs.together.ai/docs/serverless/models); `deepseek-ai/DeepSeek-V4.1-Flash` is another chat model there.
- Pick a serverless model. Together's passthrough models answer only streaming requests, so they need `ragfuse ask`, `ask_stream()` or `POST /query/stream` (we have not tried them).

## OpenRouter

```ini
RAGFUSE_LLM_PROVIDER=openai
RAGFUSE_LLM_API_BASE_URL=https://openrouter.ai/api/v1
RAGFUSE_LLM_MODEL=openai/gpt-5.2
OPENAI_API_KEY=<your OpenRouter key>
```

- Keys: create one in your OpenRouter account. Models: any ID from [openrouter.ai/models](https://openrouter.ai/models), written as `provider/model`.
- OpenRouter ignores settings a model doesn't support. Its attribution headers (`HTTP-Referer`, `X-OpenRouter-Title`) are optional, and RAGFuse doesn't send them.

## If it doesn't work

| Error | Usual cause |
|---|---|
| `OpenAI selected but no API key provided` | `OPENAI_API_KEY` is not set. Put the service's key there. |
| `Error code: 404` | The base URL is missing its path, for example `/v1` (Groq needs `/openai/v1`). |
| `Error code: 401` | The key belongs to a different service or was revoked. |
| Model not found | Copy the model ID exactly from the service's model list. |
