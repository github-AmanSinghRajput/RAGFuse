from __future__ import annotations
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from ..interfaces import EmbeddingProvider

class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedding_model = HuggingFaceEmbeddings(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embedding_model.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embedding_model.embed_query(text)

    def get_dimension(self) -> int:
        # langchain-huggingface exposes the underlying client similarly
        return self.embedding_model.client.get_sentence_embedding_dimension()
