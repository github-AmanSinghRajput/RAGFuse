from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .models import ConfigurationError, RetryConfig

from dotenv import find_dotenv, load_dotenv

# Read the `.env` of the project that uses RAGFuse (the working directory and
# its parents), not one next to the installed package. Existing environment
# variables always win.
load_dotenv(find_dotenv(usecwd=True))




# =========================
# Enums/Choices
# =========================

EmbeddingProviderName = Literal["huggingface", "openai", "cohere"]
VectorStoreName = Literal["chroma", "pinecone", "weaviate", "qdrant", "pgvector"]
LLMProviderName = Literal[
    "openai",             # API
    "anthropic",          # API
    "gemini",             # API
    "mistral", "groq", "cohere",  # API
    "huggingface_local",  # local (Transformers)
    "ollama"              # local/daemon
]


# =========================
# Sub-configs
# =========================

class EmbeddingConfig(BaseModel):
    provider: EmbeddingProviderName = "huggingface"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32


class VectorStoreConfig(BaseModel):
    provider: VectorStoreName = "chroma"
    # Generic options used across providers
    collection: str = "default"
    persist_directory: Optional[str] = "./chroma_db"  # for Chroma (aligned with README)
    # Pinecone
    pinecone_api_key: Optional[str] = None
    pinecone_environment: Optional[str] = None
    pinecone_index: Optional[str] = None
    pinecone_namespace: Optional[str] = None
    # Weaviate
    weaviate_url: Optional[str] = None
    weaviate_api_key: Optional[str] = None
    weaviate_class: Optional[str] = None
    # gRPC endpoint for the v4 client. Defaults: the URL's host, port 50051.
    # Weaviate Cloud picks its own and ignores these.
    weaviate_grpc_host: Optional[str] = None
    weaviate_grpc_port: Optional[int] = Field(None, ge=1, le=65535)
    # Hybrid search balance (Weaviate and pgvector): 0 = keywords only, 1 = meaning (vectors) only.
    hybrid_alpha: Optional[float] = Field(None, ge=0.0, le=1.0)
    # The 1.1 name for the same setting, used when hybrid_alpha is not set.
    weaviate_hybrid_alpha: float = Field(0.5, ge=0.0, le=1.0)
    # Qdrant: a server (url, plus api_key for Qdrant Cloud), or else a local folder (path).
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_path: Optional[str] = None  # default ./qdrant_db
    # PostgreSQL with pgvector: postgresql://user:password@host:5432/database
    pgvector_url: Optional[str] = None


class LLMConfig(BaseModel):
    provider: LLMProviderName = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 1000
    # Accepted so older settings keep loading; it changes nothing. See RAGPipeline.ask_stream.
    streaming: bool = False

    # API keys / endpoints
    api_key_openai: Optional[str] = None
    api_key_anthropic: Optional[str] = None
    api_key_gemini: Optional[str] = None
    api_key_mistral: Optional[str] = None
    api_key_groq: Optional[str] = None
    api_key_cohere: Optional[str] = None
    api_base_url: Optional[str] = None  # custom base (e.g., self-hosted/vLLM)

    # Local/HF
    device: Optional[str] = None  # "cuda" | "cpu"
    dtype: Optional[str] = None   # "auto" | "float16" | "bfloat16" | etc.
    trust_remote_code: bool = False

    retry: RetryConfig = Field(default_factory=RetryConfig)


class RerankConfig(BaseModel):
    """A second look at the passages a search found, with a model that runs locally."""
    enabled: bool = False
    # English. For other languages: BAAI/bge-reranker-v2-m3 (2.3 GB).
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"


class ProcessingConfig(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_documents_per_query: int = 5


class APIConfig(BaseModel):
    """REST server config (`ragfuse serve`)."""
    # Only this machine by default. Set 0.0.0.0 (with auth enabled) to serve a network.
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False
    auth_enabled: bool = False
    auth_token: Optional[str] = None
    # Read the client address from X-Forwarded-For. Enable only behind a reverse
    # proxy that sets that header; otherwise callers can spoof it.
    trust_proxy_headers: bool = False
    rate_limit_enabled: bool = False
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    max_upload_size_mb: int = 10
    max_upload_files: int = 10
    allowed_upload_extensions: list[str] = Field(
        default_factory=lambda: [".txt", ".pdf", ".docx"]
    )


class RAGConfig(BaseModel):
    """Top-level config object that the pipeline will consume."""
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    @model_validator(mode="after")
    def validate_cross_dependencies(self) -> "RAGConfig":
        # Example: if provider is openai, require api_key_openai either in config or env
        if self.llm.provider == "openai" and not (
            self.llm.api_key_openai or os.getenv("OPENAI_API_KEY")
        ):
            raise ConfigurationError(
                "OpenAI selected but no API key provided. "
                "Set `llm.api_key_openai` or environment variable `OPENAI_API_KEY`."
            )
        if self.api.auth_enabled and not self.api.auth_token:
            raise ConfigurationError(
                "API authentication is enabled but no auth token is configured. "
                "Set `api.auth_token` or environment variable `RAGFUSE_API_AUTH_TOKEN`."
            )
        if self.api.rate_limit_requests < 1:
            raise ConfigurationError("API rate_limit_requests must be >= 1.")
        if self.api.rate_limit_window_seconds < 1:
            raise ConfigurationError("API rate_limit_window_seconds must be >= 1.")
        if self.api.max_upload_size_mb < 1:
            raise ConfigurationError("API max_upload_size_mb must be >= 1.")
        if self.api.max_upload_files < 1:
            raise ConfigurationError("API max_upload_files must be >= 1.")
        return self

    @staticmethod
    def _from_yaml(path: Union[str, Path]) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise ConfigurationError(f"Config file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge override into base (in-place like), returns merged dict."""
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k] = RAGConfig._merge(base[k], v)  # type: ignore
            else:
                base[k] = v
        return base

    @classmethod
    def from_sources(
        cls,
        dict_config: Optional[Dict[str, Any]] = None,
        yaml_path: Optional[Union[str, Path]] = None,
        env_prefix: str = "RAGFUSE_",
    ) -> "RAGConfig":
        """
        Build a config from multiple sources with precedence:
        environment variables  <  yaml_path  <  dict_config.
        """
        merged: Dict[str, Any] = {}

        # 1) env
        env_cfg = env_to_config(prefix=env_prefix)
        merged = cls._merge(merged, env_cfg)

        # 2) yaml
        if yaml_path:
            y = cls._from_yaml(yaml_path)
            merged = cls._merge(merged, y)

        # 3) dict overrides
        if dict_config:
            merged = cls._merge(merged, dict_config)

        return cls(**merged)


# =========================
# Environment Loader
# =========================

def env_to_config(prefix: str = "RAGFUSE_") -> Dict[str, Any]:
    """
    Convert environment variables into a nested config dict.
    Uses keys like:
      RAGFUSE_EMBEDDINGS_PROVIDER
      RAGFUSE_EMBEDDINGS_MODEL
      RAGFUSE_VECTOR_STORE_PROVIDER
      RAGFUSE_VECTOR_STORE_COLLECTION
      RAGFUSE_RERANK_ENABLED
      RAGFUSE_RERANK_MODEL
      RAGFUSE_LLM_PROVIDER
      RAGFUSE_LLM_MODEL
      RAGFUSE_LLM_TEMPERATURE
      RAGFUSE_LLM_MAX_TOKENS
      RAGFUSE_LLM_API_KEY_OPENAI
      RAGFUSE_LLM_DEVICE
      RAGFUSE_PROCESSING_CHUNK_SIZE
      RAGFUSE_PROCESSING_CHUNK_OVERLAP
      RAGFUSE_API_HOST
      RAGFUSE_API_PORT
    """
    def get(name: str) -> Optional[str]:
        return os.getenv(prefix + name)

    cfg: Dict[str, Any] = {}

    # embeddings
    emb: Dict[str, Any] = {}
    if v := get("EMBEDDINGS_PROVIDER"):
        emb["provider"] = v.lower()
    if v := get("EMBEDDINGS_MODEL"):
        emb["model"] = v
    if v := get("EMBEDDINGS_BATCH_SIZE"):
        emb["batch_size"] = v
    if emb:
        cfg["embeddings"] = emb

    # vector store
    vs: Dict[str, Any] = {}
    if v := get("VECTOR_STORE_PROVIDER"):
        vs["provider"] = v.lower()
    if v := get("VECTOR_STORE_COLLECTION"):
        vs["collection"] = v
    if v := get("VECTOR_STORE_PERSIST_DIRECTORY"):
        vs["persist_directory"] = v
    # pinecone
    if v := get("VECTOR_STORE_PINECONE_API_KEY"):
        vs["pinecone_api_key"] = v
    if v := get("VECTOR_STORE_PINECONE_ENVIRONMENT"):
        vs["pinecone_environment"] = v
    if v := get("VECTOR_STORE_PINECONE_INDEX"):
        vs["pinecone_index"] = v
    if v := get("VECTOR_STORE_PINECONE_NAMESPACE"):
        vs["pinecone_namespace"] = v
    # weaviate
    if v := get("VECTOR_STORE_WEAVIATE_URL"):
        vs["weaviate_url"] = v
    if v := get("VECTOR_STORE_WEAVIATE_API_KEY"):
        vs["weaviate_api_key"] = v
    if v := get("VECTOR_STORE_WEAVIATE_CLASS"):
        vs["weaviate_class"] = v
    if v := get("VECTOR_STORE_WEAVIATE_GRPC_HOST"):
        vs["weaviate_grpc_host"] = v
    if v := get("VECTOR_STORE_WEAVIATE_GRPC_PORT"):
        vs["weaviate_grpc_port"] = v
    if v := get("VECTOR_STORE_WEAVIATE_HYBRID_ALPHA"):
        vs["weaviate_hybrid_alpha"] = v
    if v := get("VECTOR_STORE_QDRANT_URL"):
        vs["qdrant_url"] = v
    if v := get("VECTOR_STORE_QDRANT_API_KEY"):
        vs["qdrant_api_key"] = v
    if v := get("VECTOR_STORE_QDRANT_PATH"):
        vs["qdrant_path"] = v
    if v := get("VECTOR_STORE_PGVECTOR_URL"):
        vs["pgvector_url"] = v
    if v := get("VECTOR_STORE_HYBRID_ALPHA"):
        vs["hybrid_alpha"] = v
    if vs:
        cfg["vector_store"] = vs

    # rerank
    rerank: Dict[str, Any] = {}
    if v := get("RERANK_ENABLED"):
        rerank["enabled"] = v.lower() in {"1", "true", "yes"}
    if v := get("RERANK_MODEL"):
        rerank["model"] = v
    if rerank:
        cfg["rerank"] = rerank

    # llm
    llm: Dict[str, Any] = {}
    if v := get("LLM_PROVIDER"):
        llm["provider"] = v.lower()
    if v := get("LLM_MODEL"):
        llm["model"] = v
    if v := get("LLM_TEMPERATURE"):
        llm["temperature"] = v
    if v := get("LLM_MAX_TOKENS"):
        llm["max_tokens"] = v
    if v := get("LLM_STREAMING"):
        llm["streaming"] = v.lower() in {"1", "true", "yes"}
    # keys and endpoints
    if v := get("LLM_API_KEY_OPENAI"):
        llm["api_key_openai"] = v
    if v := get("LLM_API_KEY_ANTHROPIC"):
        llm["api_key_anthropic"] = v
    if v := get("LLM_API_KEY_GEMINI"):
        llm["api_key_gemini"] = v
    if v := get("LLM_API_KEY_MISTRAL"):
        llm["api_key_mistral"] = v
    if v := get("LLM_API_KEY_GROQ"):
        llm["api_key_groq"] = v
    if v := get("LLM_API_KEY_COHERE"):
        llm["api_key_cohere"] = v
    if v := get("LLM_API_BASE_URL"):
        llm["api_base_url"] = v
    # local/hf
    if v := get("LLM_DEVICE"):
        llm["device"] = v
    if v := get("LLM_DTYPE"):
        llm["dtype"] = v
    if v := get("LLM_TRUST_REMOTE_CODE"):
        llm["trust_remote_code"] = v.lower() in {"1", "true", "yes"}
    if llm:
        cfg["llm"] = llm

    # processing
    proc: Dict[str, Any] = {}
    if v := get("PROCESSING_CHUNK_SIZE"):
        proc["chunk_size"] = v
    if v := get("PROCESSING_CHUNK_OVERLAP"):
        proc["chunk_overlap"] = v
    if v := get("PROCESSING_MAX_DOCUMENTS_PER_QUERY"):
        proc["max_documents_per_query"] = v
    if proc:
        cfg["processing"] = proc

    # api
    api: Dict[str, Any] = {}
    if v := get("API_HOST"):
        api["host"] = v
    if v := get("API_PORT"):
        api["port"] = v
    if v := get("API_DEBUG"):
        api["debug"] = v.lower() in {"1", "true", "yes"}
    if v := get("API_AUTH_ENABLED"):
        api["auth_enabled"] = v.lower() in {"1", "true", "yes"}
    if v := get("API_AUTH_TOKEN"):
        api["auth_token"] = v
    if v := get("API_TRUST_PROXY_HEADERS"):
        api["trust_proxy_headers"] = v.lower() in {"1", "true", "yes"}
    if v := get("API_RATE_LIMIT_ENABLED"):
        api["rate_limit_enabled"] = v.lower() in {"1", "true", "yes"}
    if v := get("API_RATE_LIMIT_REQUESTS"):
        api["rate_limit_requests"] = v
    if v := get("API_RATE_LIMIT_WINDOW_SECONDS"):
        api["rate_limit_window_seconds"] = v
    if v := get("API_MAX_UPLOAD_SIZE_MB"):
        api["max_upload_size_mb"] = v
    if v := get("API_MAX_UPLOAD_FILES"):
        api["max_upload_files"] = v
    if v := get("API_ALLOWED_UPLOAD_EXTENSIONS"):
        api["allowed_upload_extensions"] = [
            item.strip().lower() for item in v.split(",") if item.strip()
        ]
    if api:
        cfg["api"] = api

    return cfg
