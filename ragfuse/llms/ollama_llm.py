# ragfuse/llms/ollama_llm.py
from __future__ import annotations

import os
import json
import time
from typing import Any, Dict, List, Optional

import requests
from sympy import content

from ragfuse.interfaces import LLMProvider
from ragfuse.models import LLMResponse


class OllamaLLM(LLMProvider):
    """
    Minimal Ollama provider for RAGFuse.

    Talks to the native Ollama REST API:
      POST /api/chat  { model, messages: [{role, content}], stream: false }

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

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **_: Any,
    ) -> LLMResponse:
        url = f"{self.base_url}/api/chat"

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

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        t0 = time.time()
        resp = requests.post(url, data=json.dumps(payload), headers={"Content-Type": "application/json"}, timeout=600)
        resp.raise_for_status()
        data = resp.json()

        content = data.get("message", {}).get("content", "")
        # Usage fields are not provided by Ollama; leave best-effort zeros
        usage = {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            "total_duration_ms": int((time.time() - t0) * 1000),
        }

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

        merged_prompt = prompt + (context_block if context_block else "")
        return self.generate(
            prompt=merged_prompt,
            system_prompt=system_prompt,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
