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
from contextlib import closing
from typing import Any, Dict, Iterator, List, Optional, Union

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


def _answer_text(candidate: Any) -> str:
    """The candidate's words, without its thinking."""
    parts = getattr(candidate.content, "parts", None) or []
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", None))


def _blocked_question(resp: Any) -> LLMError:
    feedback = getattr(resp, "prompt_feedback", None)
    reason = _name(getattr(feedback, "block_reason", None)) or "no answer returned"
    return LLMError(f"Gemini blocked the question ({reason}).")


def _request_error(e: Exception) -> LLMError:
    return LLMError(
        f"Gemini request failed: {e}. Check GEMINI_API_KEY (or RAGFUSE_LLM_API_KEY_GEMINI) "
        "and RAGFUSE_LLM_MODEL."
    )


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

    def _config(
        self, system_prompt: Optional[str], max_tokens: Optional[int], extra_params: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        return {
            "system_instruction": system_prompt or DEFAULT_SYSTEM_PROMPT,
            "max_output_tokens": int(max_tokens) if max_tokens is not None else self.max_tokens,
            **(extra_params or {}),
        }

    def generate_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,  # not sent; see the class docstring
        max_tokens: Optional[int] = None,
        streaming: bool = False,  # the full answer is returned either way; see stream_response
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        config = self._config(system_prompt, max_tokens, extra_params)
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=context_message(query, context_documents), config=config
            )
        except Exception as e:
            raise _request_error(e) from e

        if not resp.candidates:
            raise _blocked_question(resp)
        candidate = resp.candidates[0]
        finish = _name(candidate.finish_reason) or "STOP"
        return self._to_response(_answer_text(candidate), finish, resp, config["max_output_tokens"])

    def stream_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,  # not sent; see the class docstring
        max_tokens: Optional[int] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Union[str, LLMResponse]]:
        config = self._config(system_prompt, max_tokens, extra_params)
        pieces: List[str] = []
        finish = last = None
        try:
            stream = self.client.models.generate_content_stream(
                model=self.model, contents=context_message(query, context_documents), config=config
            )
            with closing(stream):
                for last in stream:  # the last chunk carries the token counts
                    if not last.candidates:
                        continue
                    candidate = last.candidates[0]
                    finish = _name(candidate.finish_reason) or finish
                    piece = _answer_text(candidate)
                    if piece:
                        pieces.append(piece)
                        yield piece
        except Exception as e:
            raise _request_error(e) from e

        if finish is None:
            if not pieces:
                raise _blocked_question(last)
            raise LLMError("The connection to Gemini closed before the answer was complete.")
        yield self._to_response("".join(pieces), finish, last, config["max_output_tokens"])

    def _to_response(self, text: str, finish: str, resp: Any, max_tokens: int) -> LLMResponse:
        """The complete answer, or an LLMError if Gemini gave none. `resp` has the token counts."""
        if finish in _BLOCKED:
            raise LLMError(f"Gemini stopped the answer ({finish}).")
        if finish == "MAX_TOKENS" and not text:
            raise LLMError(
                f"Gemini used all {max_tokens} output tokens before answering. "
                "Raise RAGFUSE_LLM_MAX_TOKENS (16000 works well)."
            )
        if finish == "MAX_TOKENS":
            logger.warning(
                "Gemini's answer was cut off at %s output tokens. Raise RAGFUSE_LLM_MAX_TOKENS "
                "(16000 works well) for complete answers.",
                max_tokens,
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
