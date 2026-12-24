from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Collection, Dict, Iterable, Iterator, List, Optional, Protocol, Tuple, Union

from .models import Document, LLMResponse


# Optional: a simple progress callback protocol (message, current, total)
class ProgressCallback(Protocol):
    def __call__(self, message: str, current: int, total: Optional[int] = None) -> None: ...


# =========================
# Embeddings
# =========================

class EmbeddingProvider(ABC):
    """Interface for embedding text and queries."""
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Return embeddings for a batch of texts in the same order."""
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Return a single embedding for a query string."""
        raise NotImplementedError

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the embedding dimension for this provider."""
        raise NotImplementedError


# =========================
# Vector Store
# =========================

class VectorStore(ABC):
    """Interface for storing and retrieving vector-embedded documents."""
    @abstractmethod
    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        """Persist documents and their embeddings."""
        raise NotImplementedError

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Return top-k (Document, score) tuples most similar to the query embedding.
        Score convention: higher means more similar (unless documented otherwise).

        `filters` arrive normalized (see ragfuse.filters). Stores that set
        `supports_hybrid = True` also receive the raw `query_text` and the
        hybrid balance `alpha` (0 = keywords only, 1 = vectors only); the
        pipeline never sends those two to other stores.
        """
        raise NotImplementedError

    @abstractmethod
    def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents by their IDs, if stored."""
        raise NotImplementedError

    @abstractmethod
    def get_collection_stats(self) -> Dict[str, Any]:
        """Return store-specific stats: size, dimensions, index info, etc."""
        raise NotImplementedError

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        """
        Delete the chunks whose `source` is exactly this one, except those in
        `keep_ids`, and return how many were deleted. The pipeline calls it after
        storing a file, so passages that are no longer in the file disappear.
        A store without it keeps them (this default deletes nothing).
        """
        return 0

    def close(self) -> None:
        """Release network connections. Stores without any keep this no-op."""


# =========================
# Reranking
# =========================

class Reranker(ABC):
    """Interface to judge how well each retrieved passage answers the question."""
    @abstractmethod
    def score(self, query: str, documents: List[Document]) -> List[float]:
        """Return one score per document, in the same order. Higher means a better match."""
        raise NotImplementedError


# =========================
# Document Processing
# =========================

class DocumentProcessor(ABC):
    """
    Interface to convert arbitrary inputs into chunked `Document`s.
    Concrete processors (PDF, Text, Markdown, Docx) should implement this.
    """
    @abstractmethod
    def process(self, source: Any) -> List[Document]:
        """
        Convert `source` (path/bytes/str) into a list of chunked Documents with metadata.
        """
        raise NotImplementedError

    @abstractmethod
    def supports_format(self, fmt: str) -> bool:
        """Return True if this processor supports the given format (e.g., 'pdf', 'txt')."""
        raise NotImplementedError


# =========================
# LLM Provider
# =========================

class LLMProvider(ABC):
    """
    Interface to generate responses from an LLM given a user query and retrieved context.
    Implementations may be API-based (OpenAI, Anthropic, Gemini, etc.) or local (HF/ollama).
    """
    @abstractmethod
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
        """
        Produce a final answer string (plus token usage, metadata, etc.).
        `streaming` changes nothing: the full answer is always returned. For an answer
        in pieces, see `stream_response`.
        """
        raise NotImplementedError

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
        """
        Yield the answer's text in pieces as it is written, and last the LLMResponse
        that `generate_response` would have returned. An error can come after some
        pieces did. A provider without its own version answers in one piece.
        """
        resp = self.generate_response(
            query,
            context_documents,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_params=extra_params,
        )
        if resp.text:
            yield resp.text
        yield resp
