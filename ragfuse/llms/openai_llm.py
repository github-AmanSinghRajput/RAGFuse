from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Union

from openai import OpenAI

from ..interfaces import LLMProvider
from ..models import Document, LLMResponse, LLMError
from .prompting import DEFAULT_SYSTEM_PROMPT, context_message

logger = logging.getLogger(__name__)

OPENAI_HOST = "api.openai.com"


class OpenAILLM(LLMProvider):
    """
    OpenAI LLM provider.
    Respects a custom base_url to support self-hosted/vLLM-compatible endpoints.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 1000,
        base_url: Optional[str] = None,
    ):
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise LLMError(
                "OpenAI API key missing. Set OPENAI_API_KEY or pass api_key."
            )
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.client = (
            OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)
        )

    def _build_messages(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str],
    ):
        return [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": context_message(query, context_documents)},
        ]

    def _params(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        extra_params: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": self._build_messages(query, context_documents, system_prompt),
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            **(extra_params or {}),
        }

    def generate_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        streaming: bool = False,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        try:
            params = self._params(
                query, context_documents, system_prompt, temperature, max_tokens, extra_params
            )
            messages = params["messages"]

            content = ""
            tokens_used = 0
            finish_reason = "stop"

            # 1) Prefer Chat Completions (OpenAI / LM Studio compatible)
            if hasattr(self.client, "chat") and hasattr(
                getattr(self.client, "chat"), "completions"
            ):
                resp = self.client.chat.completions.create(**params)
                content = getattr(resp.choices[0].message, "content", "") or ""
                usage = getattr(resp, "usage", None)
                tokens_used = int(getattr(usage, "total_tokens", 0) or 0)
                finish_reason = (
                    getattr(resp.choices[0], "finish_reason", "stop") or "stop"
                )

            # 2) Fallback: Responses API (some fakes use this)
            elif hasattr(self.client, "responses") and hasattr(
                self.client.responses, "create"
            ):
                # collapse messages to simple text for fakes
                joined = "\n\n".join(
                    f"[{m['role'].upper()}]\n{m['content']}" for m in messages
                )
                r = self.client.responses.create(
                    model=self.model,
                    input=joined,
                    temperature=params["temperature"],
                    max_output_tokens=params["max_tokens"],
                )
                # try the common attributes used by fakes
                content = (
                    getattr(r, "output_text", "")
                    or getattr(r, "text", "")
                    or getattr(r, "content", "")
                    or ""
                )
                usage = getattr(r, "usage", None)
                tokens_used = int(getattr(usage, "total_tokens", 0) or 0)
                finish_reason = getattr(r, "finish_reason", "stop") or "stop"

            else:
                raise LLMError("The OpenAI client has no chat.completions or responses API.")

            return LLMResponse(
                text=content,
                tokens_used=tokens_used,
                model_name=self.model,
                finish_reason=finish_reason,
                metadata={"provider": "openai"},
            )

        except Exception as e:
            raise LLMError(f"OpenAI generation failed: {e}") from e

    def stream_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Union[str, LLMResponse]]:
        pieces: List[str] = []
        tokens_used = 0
        finish_reason = None
        try:
            params = self._params(
                query, context_documents, system_prompt, temperature, max_tokens, extra_params
            )
            params["stream"] = True
            # A stream reports its token count only when asked. Ask OpenAI alone: some
            # compatible servers refuse a request with this option.
            if self.client.base_url.host == OPENAI_HOST:
                params.setdefault("stream_options", {"include_usage": True})
            with self.client.chat.completions.create(**params) as stream:
                for chunk in stream:
                    if chunk.usage:
                        tokens_used = int(chunk.usage.total_tokens or 0)
                    if not chunk.choices:  # the last chunk can carry the token count alone
                        continue
                    finish_reason = chunk.choices[0].finish_reason or finish_reason
                    piece = chunk.choices[0].delta.content
                    if piece:
                        pieces.append(piece)
                        yield piece
        except Exception as e:
            raise LLMError(f"OpenAI generation failed: {e}") from e

        if finish_reason is None:  # not an error: a compatible server may simply not send one
            logger.warning("%s ended the answer without saying why; it may be incomplete.", self.model)
        yield LLMResponse(
            text="".join(pieces),
            tokens_used=tokens_used,
            model_name=self.model,
            finish_reason=finish_reason or "unknown",
            metadata={"provider": "openai"},
        )
