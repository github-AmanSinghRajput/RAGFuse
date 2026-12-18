# Gemini (Google)

RAGFuse can answer with Google's Gemini models through the official `google-genai` Python SDK.

## Install

```bash
pip install "ragfuse-ai[gemini]"
```

## Credentials

Create an API key in Google AI Studio ([how](https://aistudio.google.com/docs/api-key)), then set it:

```ini
GEMINI_API_KEY=...
```

`RAGFUSE_LLM_API_KEY_GEMINI` works too. The SDK also reads `GOOGLE_API_KEY`, and uses it when both `GOOGLE_API_KEY` and `GEMINI_API_KEY` are set.

## Environment

```ini
RAGFUSE_LLM_PROVIDER=gemini
# Optional. Default: gemini-3.8-flash
RAGFUSE_LLM_MODEL=gemini-3.8-flash
# Optional. Default for Gemini: 16000
RAGFUSE_LLM_MAX_TOKENS=16000
```

Any model ID from Google's [model list](https://aistudio.google.com/docs/models) works, for example `gemini-3.5-flash-lite` for lower cost.

## Notes

- **Thinking counts toward `max_tokens`.** Current Gemini models think before they answer, so RAGFuse uses 16000 output tokens for Gemini unless you set `RAGFUSE_LLM_MAX_TOKENS`. If the limit is too low to finish, you get an error that says so instead of an empty answer.
- **`RAGFUSE_LLM_TEMPERATURE` is ignored for Gemini.** Google deprecates sampling settings on current Gemini models.
- **Faster, cheaper answers:** lower the thinking level per question in Python:

  ```python
  pipe.ask("What is RAG?", extra_llm_params={"thinking_config": {"thinking_level": "low"}})
  ```

- **Blocked questions or answers:** if Gemini's safety filters block the question or the answer, `ask` raises an error naming the reason.
- **Through a gateway or proxy:** set `RAGFUSE_LLM_API_BASE_URL` to its address.
