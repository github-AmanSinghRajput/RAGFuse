from __future__ import annotations

import threading
from typing import Any, Dict, Iterator, List, Optional, Union

from ..interfaces import LLMProvider
from ..models import Document, LLMResponse, LLMError
from .prompting import DEFAULT_SYSTEM_PROMPT, context_message

Prompt = Union[str, List[Dict[str, str]]]  # plain text, or chat messages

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
    The model gets the same prompt as the API LLMs, in its own chat format if it has one.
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

    def _prompt(self, query: str, context_documents: List[Document], system_prompt: Optional[str]) -> Prompt:
        """Chat messages for a model with a chat format, plain text for one without.

        A chat model given plain text doesn't know its turn has ended, and writes on
        until it reaches the length limit.
        """
        system = system_prompt or DEFAULT_SYSTEM_PROMPT
        user = context_message(query, context_documents)
        if not getattr(self.tokenizer, "chat_template", None):
            return f"{system}\n\n{user}\nAnswer:"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            self.tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception:  # some formats, such as Gemma's, have no system role
            messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
        return messages

    def _generate(
        self, prompt: Prompt, temperature: Optional[float], max_tokens: Optional[int], **options: Any
    ) -> List[Dict[str, Any]]:
        temp = self.temperature if temperature is None else float(temperature)
        return self._pipe(
            prompt,
            max_new_tokens=self.max_tokens if max_tokens is None else int(max_tokens),
            temperature=temp,
            do_sample=temp > 0,
            top_p=0.95,
            top_k=50,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            return_full_text=False,
            **options,
        )

    # ---- required by RAGPipeline ----
    def generate_response(
        self,
        query: str,
        context_documents: List[Document],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        streaming: bool = False,  # the full answer is returned either way; see stream_response
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        prompt = self._prompt(query, context_documents, system_prompt)
        out = self._generate(prompt, temperature, max_tokens)
        return self._to_response(prompt, out[0]["generated_text"])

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
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        prompt = self._prompt(query, context_documents, system_prompt)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        reader_left = threading.Event()
        failure: List[Exception] = []

        def write() -> None:
            # The model writes in this thread and the caller reads from the streamer.
            stop = StoppingCriteriaList([lambda input_ids, scores, **_: reader_left.is_set()])
            try:
                self._generate(prompt, temperature, max_tokens, streamer=streamer, stopping_criteria=stop)
            except Exception as e:
                failure.append(e)
                streamer.end()  # or the reader waits forever

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        pieces: List[str] = []
        try:
            for piece in streamer:
                if piece:
                    pieces.append(piece)
                    yield piece
        finally:
            reader_left.set()
            writer.join()
        if failure:
            raise LLMError(f"Local generation failed: {failure[0]}") from failure[0]
        yield self._to_response(prompt, "".join(pieces))

    def _to_response(self, prompt: Prompt, gen: str) -> LLMResponse:
        # Approx token count
        try:
            if not isinstance(prompt, str):
                prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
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
