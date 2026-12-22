# ragfuse/llms/gemini_llm.py
"""
Google Gemini LLM provider, on the official `google-genai` SDK.

Install with ``pip install "ragfuse-ai[gemini]"`` and set
``RAGFUSE_LLM_PROVIDER=gemini``. The key comes from
``RAGFUSE_LLM_API_KEY_GEMINI`` or ``GEMINI_API_KEY`` (the SDK also reads
``GOOGLE_API_KEY``, which wins when both of its variables are set).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from ..interfaces import LLMProvider
from ..models import Document, LLMError, LLMResponse
from .prompting import DEFAULT_SYSTEM_PROMPT, context_message

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.8-flash"
# Gemini models think before they answer, and thinking counts toward max_output_tokens.
DEFAULT_MAX_TOKENS = 16000
# Finish reasons that mean Gemini withheld the answer rather than finishing it.
_BLOCKED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}


def _name(value: Any) -> Optional[str]:
    """An SDK enum's name ('STOP'), or the value itself as text."""
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


class GeminiLLM(LLMProvider):
    """
    Gemini as the answering model.

    ``temperature`` is accepted for interface parity and never sent: Google
    deprecates sampling settings on current Gemini models. To trade depth for
    speed, pass ``extra_params={"thinking_config": {"thinking_level": "low"}}``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.max_tokens = int(max_tokens or DEFAULT_MAX_TOKENS)
        options: Dict[str, Any] = {}
        if api_key:
            options["api_key"] = api_key
        if base_url:
            options["http_options"] = types.HttpOptions(base_url=base_url)
        try:
            self.client = genai.Client(**options)
        except ValueError as e:
            raise LLMError(
                f"Gemini is not set up: {e} Set GEMINI_API_KEY (or RAGFUSE_LLM_API_KEY_GEMINI)."
            ) from e

    def generate_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,  # not sent; see the class docstring
        max_tokens: Optional[int] = None,
        streaming: bool = False,  # the full answer is returned either way
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        config: Dict[str, Any] = {
            "system_instruction": system_prompt or DEFAULT_SYSTEM_PROMPT,
            "max_output_tokens": int(max_tokens) if max_tokens is not None else self.max_tokens,
        }
        config.update(extra_params or {})
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=context_message(query, context_documents), config=config
            )
        except Exception as e:
            raise LLMError(
                f"Gemini request failed: {e}. Check GEMINI_API_KEY (or RAGFUSE_LLM_API_KEY_GEMINI) "
                "and RAGFUSE_LLM_MODEL."
            ) from e

        feedback = getattr(resp, "prompt_feedback", None)
        if not resp.candidates:
            reason = _name(getattr(feedback, "block_reason", None)) or "no answer returned"
            raise LLMError(f"Gemini blocked the question ({reason}).")

        candidate = resp.candidates[0]
        finish = _name(candidate.finish_reason) or "STOP"
        if finish in _BLOCKED:
            raise LLMError(f"Gemini stopped the answer ({finish}).")

        parts = getattr(candidate.content, "parts", None) or []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", None))
        if finish == "MAX_TOKENS" and not text:
            raise LLMError(
                f"Gemini used all {config['max_output_tokens']} output tokens before answering. "
                "Raise RAGFUSE_LLM_MAX_TOKENS (16000 works well)."
            )
        if finish == "MAX_TOKENS":
            logger.warning(
                "Gemini's answer was cut off at %s output tokens. Raise RAGFUSE_LLM_MAX_TOKENS "
                "(16000 works well) for complete answers.",
                config["max_output_tokens"],
            )

        usage = resp.usage_metadata
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        thought_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
        total = getattr(usage, "total_token_count", None) or prompt_tokens + output_tokens + thought_tokens
        return LLMResponse(
            text=text,
            tokens_used=int(total),
            model_name=getattr(resp, "model_version", None) or self.model,
            finish_reason=finish,
            metadata={
                "provider": "gemini",
                "usage": {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "thought_tokens": thought_tokens},
                "response_id": getattr(resp, "response_id", None),
            },
        )
