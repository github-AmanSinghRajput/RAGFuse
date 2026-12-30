from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# =========================
# Exceptions
# =========================

class RAGFuseError(Exception):
    """Base exception for RAGFuse."""
    pass


class ConfigurationError(RAGFuseError):
    """Raised when configuration is invalid or incomplete."""
    pass


class CollectionNameError(ConfigurationError):
    """Raised when a collection name would share storage with a differently spelled one."""
    pass


class DocumentProcessingError(RAGFuseError):
    """Raised when document processing fails."""
    pass


class EmbeddingError(RAGFuseError):
    """Raised when embedding generation fails."""
    pass


class VectorStoreError(RAGFuseError):
    """Raised when vector store operations fail."""
    pass


class RerankerError(RAGFuseError):
    """Raised when the retrieved passages can't be reranked."""
    pass


class LLMError(RAGFuseError):
    """Raised when LLM operations fail."""
    pass


# =========================
# Core Data Structures
# =========================

@dataclass
class Document:
    """A single (optionally chunked) document unit stored/retrieved from a vector store."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None
    source: Optional[str] = None
    chunk_index: Optional[int] = None


def _page_number(value: Any) -> Optional[int]:
    """The page, also from a store that returns every number as a float. None if it isn't one."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def passage_place(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Where a passage came from: its `source`, and when known its `page`, its `last_page`
    (if it runs over more than one) and, for scans, its `spots`: a list of
    {"page": 1, "box": [left, top, right, bottom]}, the box as fractions of the page.
    """
    metadata = metadata or {}
    place: Dict[str, Any] = {"source": metadata.get("source")}
    for key in ("page", "last_page"):
        page = _page_number(metadata.get(key))
        if page is not None:
            place[key] = page
    try:
        spots = json.loads(metadata.get("spots") or "")
    except (TypeError, ValueError):  # none, or a field of the user's own with that name
        return place
    if isinstance(spots, list):
        place["spots"] = spots
    return place


def source_label(metadata: Optional[Dict[str, Any]]) -> Optional[str]:
    """The source for people to read: "boiler.pdf, page 2", "plan.pptx, slides 2-3" or "parts.xlsx, sheet 1"."""
    place = passage_place(metadata)
    source, page, last = place["source"], place.get("page"), place.get("last_page")
    if not source or page is None:
        return source
    unit = {".pptx": "slide", ".xlsx": "sheet"}.get(str(source)[-5:].lower(), "page")
    return f"{source}, {unit} {page}" if last in (None, page) else f"{source}, {unit}s {page}-{last}"


@dataclass
class RAGResponse:
    """Final response object returned by the pipeline."""
    answer: str
    sources: List[Document] = field(default_factory=list)
    confidence_score: float = 0.0
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    embeddings: List[List[float]]
    dimension: int
    model_name: str
    processing_time: float = 0.0


@dataclass
class LLMResponse:
    """Result of text generation from an LLM provider."""
    text: str
    tokens_used: int = 0
    model_name: str = ""
    finish_reason: str = "stop"
    metadata: Dict[str, Any] = field(default_factory=dict)


# =========================
# Retry & Resilience (config subset)
# =========================

@dataclass
class RetryConfig:
    """General-purpose retry settings for networked providers."""
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
