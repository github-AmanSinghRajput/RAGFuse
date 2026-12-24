# ragfuse/llms/ollama_llm.py
from __future__ import annotations

import os
import json
from typing import Any, Dict, Iterator, List, Optional, Union

import requests

from ragfuse.interfaces import LLMProvider
from ragfuse.models import Document, LLMError, LLMResponse


class OllamaLLM(LLMProvider):
    """
    Minimal Ollama provider for RAGFuse.

    Talks to the native Ollama REST API:
      POST /api/chat  { model, messages: [{role, content}], stream: true or false }

    Env vars:
      OLLAMA_BASE_URL (default: http://localhost:11434)
      RAGFUSE_LLM_MODEL (e.g., qwen2.5:7b-instruct)
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.model = model or os.getenv("RAGFUSE_LLM_MODEL") or "qwen2.5:7b-instruct"
        self.temperature = temperature
        self.max_tokens = max_tokens  # Ollama uses 'num_predict'; we’ll map if provided

    def name(self) -> str:
        return f"ollama::{self.model}"

    def _payload(
        self,
        prompt: str,
        system_prompt: Optional[str],
        stop: Optional[List[str]],
        max_tokens: Optional[int],
        temperature: Optional[float],
        stream: bool,
    ) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Map params to Ollama’s schema
        options: Dict[str, Any] = {"temperature": temperature if temperature is not None else self.temperature}
        ntoks = max_tokens if max_tokens is not None else self.max_tokens
        if ntoks is not None:
            options["num_predict"] = int(ntoks)
        if stop:
            options["stop"] = stop  # Ollama accepts list of stop strings

        return {"model": self.model, "messages": messages, "stream": stream, "options": options}

    def _post(self, payload: Dict[str, Any], **kwargs: Any) -> requests.Response:
        return requests.post(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=600,
            **kwargs,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **_: Any,
    ) -> LLMResponse:
        payload = self._payload(prompt, system_prompt, stop, max_tokens, temperature, stream=False)
        resp = self._post(payload)
        resp.raise_for_status()
        data = resp.json()
        return self._to_response(data.get("message", {}).get("content", ""), data, payload["options"])

    def _to_response(self, content: str, data: Dict[str, Any], options: Dict[str, Any]) -> LLMResponse:
        """`data` is Ollama's closing message, which carries the counters."""
        # Convert Ollama counters to your schema
        total_tokens = int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0))

        return LLMResponse(
            text=content,
            tokens_used=total_tokens,
            model_name=self.model,
            finish_reason=str(data.get("done_reason", "stop")),
            metadata={
                "provider": "ollama",
                "base_url": self.base_url,
                "options": options,
                # keep raw timings/counters for debugging:
                "raw": {
                    "prompt_eval_count": data.get("prompt_eval_count"),
                    "eval_count": data.get("eval_count"),
                    "total_duration": data.get("total_duration"),
                    "load_duration": data.get("load_duration"),
                    "prompt_eval_duration": data.get("prompt_eval_duration"),
                    "eval_duration": data.get("eval_duration"),
                },
            },
        )

    @staticmethod
    def _merged_prompt(prompt: str, context_docs: Optional[List]) -> str:
        # Concatenate retrieved docs into a context block
        context_block = ""
        if context_docs:
            try:
                # Each item is likely a ragfuse.models.Document with .content
                parts = []
                for i, d in enumerate(context_docs, 1):
                    text = getattr(d, "content", str(d))
                    parts.append(f"[Doc {i}]\n{text}")
                context_block = "\n\nContext:\n" + "\n\n".join(parts)
            except Exception:
                pass

        return prompt + (context_block if context_block else "")

    def generate_response(
        self,
        prompt: str,
        context_docs: Optional[List] = None,
        system_prompt: Optional[str] = None,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        return self.generate(
            prompt=self._merged_prompt(prompt, context_docs),
            system_prompt=system_prompt,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def stream_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_params: Optional[Dict[str, Any]] = None,  # not used, as in generate_response
    ) -> Iterator[Union[str, LLMResponse]]:
        prompt = self._merged_prompt(query, context_documents)
        payload = self._payload(prompt, system_prompt, None, max_tokens, temperature, stream=True)
        pieces: List[str] = []
        last: Dict[str, Any] = {}
        try:
            with self._post(payload, stream=True) as resp:
                if not resp.ok:
                    raise LLMError(f"Ollama answered {resp.status_code}: {resp.text[:500]}")
                for line in resp.iter_lines():  # one JSON object per line
                    if not line:
                        continue
                    last = json.loads(line)
                    if "error" in last:
                        raise LLMError(f"Ollama stopped the answer: {last['error']}")
                    piece = last.get("message", {}).get("content")
                    if piece:
                        pieces.append(piece)
                        yield piece
        except (requests.RequestException, ValueError) as e:
            raise LLMError(f"Ollama request failed: {e}. Is Ollama running at {self.base_url}?") from e
        if not last.get("done"):
            raise LLMError("The connection to Ollama closed before the answer was complete.")
        yield self._to_response("".join(pieces), last, payload["options"])
