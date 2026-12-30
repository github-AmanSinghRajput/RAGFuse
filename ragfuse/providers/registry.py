from __future__ import annotations
from typing import Any, Dict, Type
import os
from ..interfaces import EmbeddingProvider, VectorStore, Reranker, LLMProvider
from ..models import ConfigurationError
from ..config import RAGConfig
from ..llms.ollama_llm import OllamaLLM
from ..llms.hf_local_llm import HFLocalLLM

# Embeddings
from ..embeddings.huggingface import HuggingFaceEmbeddingProvider

# Vector stores (Pinecone and Weaviate are optional extras, imported on use)
from ..retrievers.chroma import ChromaStore

# Rerankers
from ..rerankers.huggingface import HuggingFaceReranker

# LLMs
from ..llms.openai_llm import OpenAILLM


def create_embedding_provider(cfg: RAGConfig) -> EmbeddingProvider:
    provider = cfg.embeddings.provider
    if provider == "huggingface":
        return HuggingFaceEmbeddingProvider(model_name=cfg.embeddings.model)
    # (Future) elif provider == "openai": ...
    # (Future) elif provider == "cohere": ...
    raise ConfigurationError(f"Unsupported embedding provider: {provider}")


def _missing_extra(store: str, extra: str, exc: ImportError) -> ConfigurationError:
    old_client = not isinstance(exc, ModuleNotFoundError) or (exc.name or "").startswith("weaviate.")
    if extra == "weaviate" and old_client:
        # weaviate imports but its v4 API doesn't: weaviate-client 3, as RAGFuse 1.0 installed.
        return ConfigurationError(
            "RAGFuse needs weaviate-client 4, and an older one is installed. "
            'Upgrade it with: pip install -U "ragfuse-ai[weaviate]"'
        )
    return ConfigurationError(
        f'{store} support is not installed. Install it with: pip install "ragfuse-ai[{extra}]"'
    )


def create_vector_store(cfg: RAGConfig, embedding_provider: EmbeddingProvider) -> VectorStore:
    provider = cfg.vector_store.provider

    if provider == "chroma":
        if not hasattr(embedding_provider, "embedding_model"):
            raise ConfigurationError(
                "Chroma requires a LangChain Embeddings object. Use HuggingFaceEmbeddingProvider."
            )
        lc_embeddings = getattr(embedding_provider, "embedding_model")
        return ChromaStore(
            embedding_model=lc_embeddings,
            collection_name=cfg.vector_store.collection,
            persist_directory=cfg.vector_store.persist_directory or "./chroma_db",
        )

    if provider == "pinecone":
        try:
            from ..retrievers.pinecone_store import PineconeStore
        except ModuleNotFoundError as exc:
            raise _missing_extra("Pinecone", "pinecone", exc) from exc
        dim = embedding_provider.get_dimension()
        index_name = (
            cfg.vector_store.pinecone_index
            or f"ragfuse-{cfg.vector_store.collection}"
        )
        namespace = cfg.vector_store.pinecone_namespace or cfg.vector_store.collection
        # Reuse environment field as region if provided; fallback to us-east-1
        region = cfg.vector_store.pinecone_environment or "us-east-1"
        return PineconeStore(
            api_key=cfg.vector_store.pinecone_api_key,
            index_name=index_name,
            dimension=dim,
            namespace=namespace,
            metric="cosine",
            cloud="aws",
            region=region,
        )

    if provider == "weaviate":
        if not cfg.vector_store.weaviate_url:
            raise ConfigurationError("Weaviate selected but VECTOR_STORE_WEAVIATE_URL is missing.")

        try:
            from ..retrievers.weaviate_store import WeaviateStore, weaviate_collection_name
        except ImportError as exc:
            raise _missing_extra("Weaviate", "weaviate", exc) from exc
        return WeaviateStore(
            url=cfg.vector_store.weaviate_url,
            api_key=cfg.vector_store.weaviate_api_key,
            collection_name=weaviate_collection_name(
                cfg.vector_store.collection, cfg.vector_store.weaviate_class
            ),
            metric="cosine",
            grpc_host=cfg.vector_store.weaviate_grpc_host,
            grpc_port=cfg.vector_store.weaviate_grpc_port,
            # weaviate_class pins one Weaviate collection whatever the RAGFuse name is.
            made_for=None if cfg.vector_store.weaviate_class else cfg.vector_store.collection,
        )

    if provider == "qdrant":
        try:
            from ..retrievers.qdrant_store import QdrantStore
        except ModuleNotFoundError as exc:
            raise _missing_extra("Qdrant", "qdrant", exc) from exc
        return QdrantStore(
            collection_name=cfg.vector_store.collection,
            dimension=embedding_provider.get_dimension(),
            url=cfg.vector_store.qdrant_url,
            api_key=cfg.vector_store.qdrant_api_key,
            path=cfg.vector_store.qdrant_path,
        )

    if provider == "pgvector":
        if not cfg.vector_store.pgvector_url:
            raise ConfigurationError(
                "pgvector selected but RAGFUSE_VECTOR_STORE_PGVECTOR_URL is missing. "
                "Example: postgresql://user:password@localhost:5432/database"
            )
        try:
            from ..retrievers.pgvector_store import PgVectorStore
        except ImportError as exc:  # psycopg missing, or installed without its binary part
            raise _missing_extra("PostgreSQL", "pgvector", exc) from exc
        return PgVectorStore(
            url=cfg.vector_store.pgvector_url,
            collection_name=cfg.vector_store.collection,
            dimension=embedding_provider.get_dimension(),
        )

    raise ConfigurationError(f"Unsupported vector store provider: {provider}")



def create_reranker(cfg: RAGConfig) -> Reranker:
    return HuggingFaceReranker(model_name=cfg.rerank.model)


def check_llm_key(cfg: RAGConfig) -> None:
    """Raise if OpenAI is the LLM and has no key. Reading and searching work without one."""
    if cfg.llm.provider == "openai" and not (cfg.llm.api_key_openai or os.getenv("OPENAI_API_KEY")):
        raise ConfigurationError(
            "OpenAI selected but no API key provided. "
            "Set `llm.api_key_openai` or environment variable `OPENAI_API_KEY`."
        )


def create_llm_provider(cfg: RAGConfig) -> LLMProvider:
    check_llm_key(cfg)
    provider = cfg.llm.provider
    if provider == "openai":
        return OpenAILLM(
            api_key=cfg.llm.api_key_openai,
            model=cfg.llm.model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            base_url=cfg.llm.api_base_url,
        )
    if provider == "ollama":
        return OllamaLLM(
            # Prefer dedicated OLLAMA_BASE_URL; fall back to cfg.llm.api_base_url; else localhost
            base_url=os.getenv("OLLAMA_BASE_URL") or cfg.llm.api_base_url or "http://localhost:11434",
            model=cfg.llm.model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
        )
    
    if provider in ("huggingface_local", "hf_local", "transformers"):
        return HFLocalLLM(
            model=cfg.llm.model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            device=cfg.llm.device,
            dtype=cfg.llm.dtype,
            trust_remote_code=cfg.llm.trust_remote_code,
        )
    if provider == "anthropic":
        try:
            from ..llms.anthropic_llm import AnthropicLLM
        except ModuleNotFoundError as exc:
            raise _missing_extra("Anthropic", "anthropic", exc) from exc
        return AnthropicLLM(
            api_key=cfg.llm.api_key_anthropic,
            # The shared defaults (gpt-4o, 1000 tokens) are not Claude's.
            model=_explicit(cfg.llm, "model"),
            max_tokens=_explicit(cfg.llm, "max_tokens"),
            base_url=cfg.llm.api_base_url,
        )
    if provider == "gemini":
        try:
            from ..llms.gemini_llm import GeminiLLM
        except ModuleNotFoundError as exc:
            raise _missing_extra("Gemini", "gemini", exc) from exc
        return GeminiLLM(
            api_key=cfg.llm.api_key_gemini,
            model=_explicit(cfg.llm, "model"),
            max_tokens=_explicit(cfg.llm, "max_tokens"),
            base_url=cfg.llm.api_base_url,
        )
    raise ConfigurationError(f"Unsupported LLM provider: {provider}")


def _explicit(section: Any, name: str) -> Any:
    """A setting's value if the user set it, else None (so the provider picks its own default)."""
    return getattr(section, name) if name in section.model_fields_set else None
