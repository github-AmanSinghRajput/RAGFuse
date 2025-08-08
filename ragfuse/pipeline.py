from __future__ import annotations
from dataclasses import dataclass
from typing import List, Union, Optional
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

from ragfuse.embeddings.huggingface import HuggingFaceEmbeddingProvider
from ragfuse.retrievers.chroma import ChromaVectorStore
from ragfuse.utils.processors import TextProcessor, PDFProcessor
from dotenv import load_dotenv
load_dotenv()

@dataclass
class RAGPipelineConfig:
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_store: str = "chroma"
    collection_name: str = "ragfuse_default"
    persist_directory: str = "./chroma_db"
    chunk_size: int = 1000
    chunk_overlap: int = 200


class RAGPipeline:
    def __init__(self, config: Optional[RAGPipelineConfig] = None):
        self.config = config or RAGPipelineConfig()

        # Embeddings
        self.embedder = HuggingFaceEmbeddingProvider(self.config.embedding_model_name)

        # Vector store (only Chroma in v0)
        if self.config.vector_store != "chroma":
            raise ValueError("Only 'chroma' is supported in v0. More stores coming soon.")
        self.store = ChromaVectorStore(
            embedding_model=self.embedder.embedding_model,
            collection_name=self.config.collection_name,
            persist_directory=self.config.persist_directory,
        )

        # ✅ Add back the processors
        self.txt = TextProcessor(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        self.pdf = PDFProcessor(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )

    def add_documents(self, items: List[Union[str, Path]], assume_text: bool = False):
        """
        Ingests a list of paths or raw strings.
        - If it's a file path: detects .pdf or .txt
        - If it's a raw string: set assume_text=True OR it will try to find the file
        """
        texts: List[str] = []
        metas: List[dict] = []

        for it in items:
            if isinstance(it, Path):
                it = str(it)

            if not assume_text and isinstance(it, str) and Path(it).exists():
                # path mode
                p = Path(it)
                if p.suffix.lower() == ".pdf":
                    chunks = self.pdf.from_file(p)
                elif p.suffix.lower() in {".txt", ".md"}:
                    chunks = self.txt.from_file(p)
                else:
                    # fallback: try read as text; if fails, skip
                    try:
                        chunks = self.txt.from_file(p)
                    except Exception:
                        print(f"[skip] Unsupported file type: {p}")
                        continue
            else:
                # raw text mode
                chunks = self.txt.from_text(str(it), source="inline")

            for ch in chunks:
                texts.append(ch.text)
                metas.append(ch.metadata)

        if not texts:
            raise ValueError("No documents to ingest (after processing).")

        # Incremental add to Chroma
        self.store.add_texts(texts, metas, self.embedder.embedding_model)

    def ask(self, question: str, k: int = 5) -> str:
        """
        Retrieval + Generation
        """
        retriever = self.store.db.as_retriever(search_kwargs={"k": k})

        # Use OpenAI LLM (requires OPENAI_API_KEY in env)
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

        result = qa_chain.invoke({"query": question})
        answer = result["result"]
        sources = result["source_documents"]

        return {
            "answer": answer,
            "sources": [doc.metadata for doc in sources]
        }
