# ragfuse/llms/anthropic_llm.py
"""
Anthropic (Claude) LLM provider, on the official `anthropic` SDK.

Install with ``pip install "ragfuse-ai[anthropic]"`` and set
``RAGFUSE_LLM_PROVIDER=anthropic``. Credentials come from
``RAGFUSE_LLM_API_KEY_ANTHROPIC``, ``ANTHROPIC_API_KEY``, or an
``ant auth login`` sign-in, which the SDK finds on its own.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import anthropic

from ..interfaces import LLMProvider
from ..models import Document, LLMError, LLMResponse
from .prompting import DEFAULT_SYSTEM_PROMPT, context_message

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
# Current Claude models think before they answer, and thinking counts toward max_tokens.
DEFAULT_MAX_TOKENS = 16000
# On a policy decline, the API retries on a fallback model in the same call.
# Models without a fallback simply run alone.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
ANTHROPIC_HOST = "api.anthropic.com"
# The SDK refuses a plain request that could run past 10 minutes, which it counts as
# more output tokens than this (3600 s * tokens / 128,000 > 600 s). Longer ones stream.
MAX_PLAIN_TOKENS = 21_333


class AnthropicLLM(LLMProvider):
    """
    Claude as the answering model.

    ``temperature`` is accepted for interface parity and never sent: current
    Claude models don't take sampling settings. To trade depth for speed, pass
    ``extra_params={"output_config": {"effort": "low"}}``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        base_url: Optional[str] = None,
        refusal_fallbacks: bool = True,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.max_tokens = int(max_tokens or DEFAULT_MAX_TOKENS)
        options: Dict[str, Any] = {}
        if api_key:
            options["api_key"] = api_key
        if base_url:
            options["base_url"] = base_url
        self.client = anthropic.Anthropic(**options)
        # Server-side fallbacks are a feature of Anthropic's own API, not of gateways. Ask the
        # client where it points: the SDK also reads a gateway from ANTHROPIC_BASE_URL.
        self.refusal_fallbacks = refusal_fallbacks and self.client.base_url.host == ANTHROPIC_HOST

    def _params(
        self,
        query: str,
        context_documents: List[Document],
        system_prompt: Optional[str],
        max_tokens: Optional[int],
        extra_params: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": int(max_tokens) if max_tokens is not None else self.max_tokens,
            "system": system_prompt or DEFAULT_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": context_message(query, context_documents)}],
            **(extra_params or {}),
        }

    def _endpoint(self, params: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Where the request goes, and the request with server-side fallbacks if they apply."""
        if self.refusal_fallbacks:
            return self.client.beta.messages, {"betas": [FALLBACK_BETA], "fallbacks": "default", **params}
        return self.client.messages, params

    def _send(self, params: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
        """The complete reply and its request ID."""
        messages, params = self._endpoint(params)
        if params["max_tokens"] <= MAX_PLAIN_TOKENS:
            resp = messages.create(**params)
            return resp, getattr(resp, "_request_id", None)
        with messages.stream(**params) as stream:
            return stream.get_final_message(), stream.request_id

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
        params = self._params(query, context_documents, system_prompt, max_tokens, extra_params)
        try:
            resp, request_id = self._send(params)
        except Exception as e:
            raise self._request_error(e) from e
        return self._to_response(resp, request_id, params["max_tokens"])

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
        params = self._params(query, context_documents, system_prompt, max_tokens, extra_params)
        messages, request = self._endpoint(params)
        try:
            with messages.stream(**request) as stream:
                yield from stream.text_stream
                resp, request_id = stream.get_final_message(), stream.request_id
        except Exception as e:
            raise self._request_error(e) from e
        yield self._to_response(resp, request_id, params["max_tokens"])

    @staticmethod
    def _request_error(e: Exception) -> LLMError:
        if isinstance(e, ValueError):  # the SDK turned the request down; the key and the network are fine
            return LLMError(f"The Claude SDK did not accept this request: {e}")
        return LLMError(
            f"Anthropic request failed: {e}. Check RAGFUSE_LLM_API_KEY_ANTHROPIC or "
            "ANTHROPIC_API_KEY (or sign in with `ant auth login`) and RAGFUSE_LLM_MODEL."
        )

    def _to_response(self, resp: Any, request_id: Optional[str], max_tokens: int) -> LLMResponse:
        """The answer in a complete reply, or an LLMError if there is none."""
        if resp.stop_reason is None:
            raise LLMError("The connection to Claude closed before the answer was complete.")
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise LLMError(f"Claude declined to answer (category: {category}).")

        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        if resp.stop_reason == "max_tokens" and not text:
            raise LLMError(
                f"Claude used all {max_tokens} output tokens before answering. "
                "Raise RAGFUSE_LLM_MAX_TOKENS (16000 works well)."
            )
        if resp.stop_reason == "max_tokens":
            logger.warning(
                "Claude's answer was cut off at %s output tokens. Raise RAGFUSE_LLM_MAX_TOKENS "
                "(16000 works well) for complete answers.",
                max_tokens,
            )

        usage = resp.usage
        return LLMResponse(
            text=text,
            tokens_used=int(usage.input_tokens or 0) + int(usage.output_tokens or 0),
            model_name=getattr(resp, "model", None) or self.model,
            finish_reason=str(resp.stop_reason),
            metadata={
                "provider": "anthropic",
                "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
                "request_id": request_id,
            },
        )
