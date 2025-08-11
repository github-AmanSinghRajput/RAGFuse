from __future__ import annotations

from typing import Any, Dict, Type

from ..interfaces import EmbeddingProvider, VectorStore, LLMProvider
from ..models import ConfigurationError
from ..config import RAGConfig

# Embeddings
from ..embeddings.huggingface import HuggingFaceEmbeddingProvider

# Vector stores
from ..retrievers.chroma import ChromaStore  # make sure folder is `retrievers/`

# LLMs
from ..llms.openai_llm import OpenAILLM


def create_embedding_provider(cfg: RAGConfig) -> EmbeddingProvider:
    provider = cfg.embeddings.provider
    if provider == "huggingface":
        return HuggingFaceEmbeddingProvider(model_name=cfg.embeddings.model)
    # (Future) elif provider == "openai": ...
    # (Future) elif provider == "cohere": ...
    raise ConfigurationError(f"Unsupported embedding provider: {provider}")


def create_vector_store(cfg: RAGConfig, embedding_provider: EmbeddingProvider) -> VectorStore:
    provider = cfg.vector_store.provider

    # We need a LangChain Embeddings object for ChromaStore.
    # Our HF provider exposes `.embedding_model` (langchain_huggingface.HuggingFaceEmbeddings).
    if provider == "chroma":
        if not hasattr(embedding_provider, "embedding_model"):
            raise ConfigurationError(
                "Chroma requires a LangChain Embeddings object. "
                "Use the HuggingFace embedding provider or adapt your provider to expose `.embedding_model`."
            )
        lc_embeddings = getattr(embedding_provider, "embedding_model")
        return ChromaStore(
            embedding_model=lc_embeddings,
            collection_name=cfg.vector_store.collection,
            persist_directory=cfg.vector_store.persist_directory or "./chroma_db",
        )

    # (Future) Pinecone/Weaviate: will use cfg.vector_store.{pinecone_*, weaviate_*}
    raise ConfigurationError(f"Unsupported vector store provider: {provider}")


def create_llm_provider(cfg: RAGConfig) -> LLMProvider:
    provider = cfg.llm.provider
    if provider == "openai":
        return OpenAILLM(
            api_key=cfg.llm.api_key_openai,
            model=cfg.llm.model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            base_url=cfg.llm.api_base_url,
        )
    # (Future) elif provider == "anthropic": return AnthropicLLM(...)
    # (Future) elif provider == "gemini": return GeminiLLM(...)
    # (Future) elif provider == "huggingface_local": return HFLocalLLM(...)
    # (Future) elif provider == "ollama": return OllamaLLM(...)
    raise ConfigurationError(f"Unsupported LLM provider: {provider}")
