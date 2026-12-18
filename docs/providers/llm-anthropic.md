# Claude (Anthropic)

RAGFuse can answer with Claude through the official `anthropic` Python SDK.

## Install

```bash
pip install "ragfuse-ai[anthropic]"
```

## Credentials

Either of these works; RAGFuse lets the SDK find them:

1. Sign in once with Anthropic's CLI: `ant auth login` (opens the Claude Console in your browser; no key to copy).
2. Or set an API key from the Claude Console: `ANTHROPIC_API_KEY=sk-ant-...` (or `RAGFUSE_LLM_API_KEY_ANTHROPIC`).

## Environment

```ini
RAGFUSE_LLM_PROVIDER=anthropic
# Optional. Default: claude-opus-5-5
RAGFUSE_LLM_MODEL=claude-opus-5-5
# Optional. Default for Claude: 16000
RAGFUSE_LLM_MAX_TOKENS=16000
```

Other current models: `claude-sonnet-5-5` (faster, cheaper) and `claude-haiku-5-5` (fastest, cheapest).

## Notes

- **Thinking counts toward `max_tokens`.** Current Claude models think before they answer, so RAGFuse uses 16000 output tokens for Claude unless you set `RAGFUSE_LLM_MAX_TOKENS`. If the limit is too low to finish, you get an error that says so instead of an empty answer.
- **`RAGFUSE_LLM_TEMPERATURE` is ignored for Claude.** Current Claude models don't take sampling settings.
- **Faster, shorter answers:** lower the effort per question in Python:

  ```python
  pipe.ask("What is RAG?", extra_llm_params={"output_config": {"effort": "low"}})
  ```

- **Refusals:** if Claude declines a question for policy reasons, Anthropic's API can retry it on a fallback model in the same call. RAGFuse turns that on when it talks to Anthropic's API directly (no `RAGFUSE_LLM_API_BASE_URL`). If every model declines, `ask` raises an error that says Claude declined.
- **Through a gateway or proxy:** set `RAGFUSE_LLM_API_BASE_URL` to its address.
