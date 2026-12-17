from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ..interfaces import LLMProvider
from ..models import Document, LLMResponse, LLMError

def _lazy_imports():
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore
        return torch, AutoModelForCausalLM, AutoTokenizer, pipeline
    except Exception as e:
        raise LLMError(
            "Transformers/torch not installed. Install with: "
            'pip install "ragfuse-ai[hf-local]"'
        ) from e

def _resolve_device(user_device: Optional[str]) -> str:
    torch, *_ = _lazy_imports()
    if user_device:
        return user_device
    if getattr(torch, "cuda", None) and torch.cuda.is_available():
        return "cuda"
    try:
        # mps only relevant for mac; safe to probe
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"

def _resolve_dtype(user_dtype: Optional[str]):
    torch, *_ = _lazy_imports()
    if not user_dtype or user_dtype == "auto":
        if getattr(torch, "cuda", None) and torch.cuda.is_available():
            # Prefer bf16 on modern NVIDIA; otherwise fp16
            try:
                major, _ = torch.cuda.get_device_capability(0)
                return torch.bfloat16 if major >= 8 else torch.float16
            except Exception:
                return torch.float16
        try:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return torch.float16
        except Exception:
            pass
        return torch.float32
    mapping = {
        "float16": getattr(_lazy_imports()[0], "float16"),
        "bfloat16": getattr(_lazy_imports()[0], "bfloat16"),
        "float32": getattr(_lazy_imports()[0], "float32"),
    }
    return mapping[user_dtype]

class HFLocalLLM(LLMProvider):
    """
    Local Hugging Face LLM using `transformers` pipeline.
    Non-streaming, prompt = question + compact context block.
    """

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 512,
        device: Optional[str] = None,   # "cpu" | "cuda" | "mps" | None(auto)
        dtype: Optional[str] = "auto",  # "auto" | "float16" | "bfloat16" | "float32"
        trust_remote_code: bool = False,
    ):
        torch, AutoModelForCausalLM, AutoTokenizer, pipeline = _lazy_imports()
        self.model_name = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

        dev = _resolve_device(device)
        dt = _resolve_dtype(dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model,
            use_fast=True,
            trust_remote_code=trust_remote_code,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=dt,
            trust_remote_code=trust_remote_code,
            device_map="auto" if dev != "cpu" else None,
        )
        pipe_kwargs: Dict[str, Any] = {"model": self._model, "tokenizer": self.tokenizer}
        # A model placed by device_map is already on its device; transformers
        # refuses a second `device` for it.
        if getattr(self._model, "hf_device_map", None) is None:
            pipe_kwargs["device"] = dev
        self._pipe = pipeline("text-generation", **pipe_kwargs)

    def name(self) -> str:
        return f"hf_local::{self.model_name}"

    # ---- required by RAGPipeline ----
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
        if streaming:
            # not implemented yet (future task); keep API parity
            pass

        ctx_parts: List[str] = []
        for i, d in enumerate(context_documents, 1):
            src = d.metadata.get("source") if d.metadata else None
            header = f"[Doc {i}{f' — {src}' if src else ''}]"
            ctx_parts.append(f"{header}\n{d.content}")
        context_block = "\n\n".join(ctx_parts).strip()
        if not context_block:
            context_block = "No relevant context found."

        sys = system_prompt or (
            "You are a helpful assistant that answers using only the provided context. "
            "If context is insufficient, say you don't have enough information. "
            "Cite sources briefly like [Doc 1], [Doc 2]."
        )

        prompt = f"{sys}\n\nContext:\n{context_block}\n\nQuestion: {query}\nAnswer:"

        temp = self.temperature if temperature is None else float(temperature)
        mxt = self.max_tokens if max_tokens is None else int(max_tokens)

        # Generate (non-streaming)
        t0 = time.time()
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        out = self._pipe(
            prompt,
            max_new_tokens=mxt,
            temperature=temp,
            do_sample=temp > 0,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.0,
            pad_token_id=pad_id,
            return_full_text=False,
        )
        gen = out[0]["generated_text"]

        # Approx token count
        try:
            used = len(self.tokenizer.encode(prompt, add_special_tokens=False)) + \
                   len(self.tokenizer.encode(gen, add_special_tokens=False))
        except Exception:
            used = 0

        return LLMResponse(
            text=gen,
            tokens_used=int(used),
            model_name=self.model_name,
            finish_reason="stop",
            metadata={"provider": "huggingface_local"},
        )
