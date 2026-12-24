from __future__ import annotations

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
