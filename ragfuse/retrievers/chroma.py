from typing import List, Dict, Optional
from pathlib import Path
import os

# NEW import per deprecation notice
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ChromaVectorStore:
    """
    Thin adapter over langchain-chroma's Chroma.
    Requires an embedding function at construction.
    """

    def __init__(
        self,
        embedding_model: Embeddings,
        collection_name: str = "default",
        persist_directory: str = "./chroma_db",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        os.makedirs(persist_directory, exist_ok=True)

        # Create/load collection WITH embedding function (critical)
        self.db = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=embedding_model,
        )

    def build_from_texts(
        self,
        texts: List[str],
        metadatas: List[Dict],
        embedding_model: Optional[Embeddings] = None,  # kept for API symmetry
    ):
        # One-shot build (mostly for demos)
        self.db = Chroma.from_texts(
            texts=texts,
            metadatas=metadatas,
            embedding=embedding_model or self.db._embedding_function,  # uses provided or existing
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )

    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict]],
        embedding_model: Optional[Embeddings] = None,  # not needed if already bound
    ):
        # Incremental add. Chroma already has the embedding function bound at __init__.
        self.db.add_texts(texts=texts, metadatas=metadatas or [])

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        return self.db.similarity_search(query, k=k)
