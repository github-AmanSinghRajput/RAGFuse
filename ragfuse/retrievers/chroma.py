# was: from langchain.vectorstores import Chroma
from langchain_community.vectorstores import Chroma

# was: from langchain.schema import Document
from langchain_core.documents import Document

# was: from langchain.embeddings.base import Embeddings
from langchain_core.embeddings import Embeddings

import os

class ChromaVectorStore:
    def __init__(self, collection_name: str = "default", persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        os.makedirs(persist_directory, exist_ok=True)
        self.db = None

    def build(self, texts: list[str], metadatas: list[dict], embedding_model: Embeddings):
        self.db = Chroma.from_texts(
            texts=texts,
            metadatas=metadatas,
            embedding=embedding_model,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory
        )
        self.db.persist()

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        return self.db.similarity_search(query, k=k)
