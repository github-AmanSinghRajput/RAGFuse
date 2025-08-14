from __future__ import annotations
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from ..interfaces import EmbeddingProvider

class HuggingFaceEmbeddingProvider:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedding_model = HuggingFaceEmbeddings(model_name=model_name)
        self._dimension: int | None = None  # cache once computed

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedding_model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embedding_model.embed_query(text)

    def get_dimension(self) -> int:
        """
        Robustly determine the embedding dimension even if the underlying
        client/model object isn't exposed by langchain-huggingface.
        """
        if self._dimension is None:
            vec = self.embed_query("dim-probe")
            self._dimension = len(vec)
        return self._dimension
