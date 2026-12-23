# ragfuse/retrievers/chroma.py
from __future__ import annotations
from typing import Any, Collection, Dict, List, Optional, Tuple
import os
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings

from ..interfaces import VectorStore
from ..filters import LOGICAL, MEMBERSHIP, RANGES, normalize
from ..models import Document, VectorStoreError

def _to_lc(doc: Document) -> LCDocument:
    return LCDocument(page_content=doc.content, metadata=doc.metadata or {})

def _from_lc(lc_doc: LCDocument, score: float | None = None) -> Tuple[Document, float]:
    d = Document(content=lc_doc.page_content, metadata=dict(lc_doc.metadata or {}))
    return d, (score if score is not None else 0.0)

def _where(node: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chroma cuts a decimal such as 2020.5 down to 2020 before it compares it with
    whole numbers (chroma-core/chroma#7491, still open in 1.5.9). Only that one
    whole number comes out wrong, so it is added or left out here.
    """
    (key, spec), = node.items()
    if key in LOGICAL:
        return {key: [_where(child) for child in spec]}
    (op, value), = spec.items()
    values = value if op in MEMBERSHIP else [value]
    decimals = [v for v in values if isinstance(v, float) and not v.is_integer()]
    # Cutting goes towards zero, so each range operator is wrong on one side of it only.
    if op in RANGES and decimals and (value > 0) != (op in ("$gte", "$lt")):
        return node
    cut = sorted({int(v) for v in decimals} - {v for v in values if v not in decimals})
    if not cut:
        return node
    if op in ("$ne", "$nin", "$gt", "$lt"):  # Chroma misses it
        return {"$or": [node, {key: {"$in": cut}}]}
    return {"$and": [node, {key: {"$nin": cut}}]}  # Chroma returns it


class ChromaStore(VectorStore):
    """
    Adapter over langchain-chroma's Chroma that matches our VectorStore interface.
    IMPORTANT: We bind an embedding_function at init; Chroma then handles vectorization.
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

        self.db = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=embedding_model,
        )

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        # Chroma recomputes embeddings via the bound embedding fn; we ignore the passed-in vectors.
        try:
            lc_docs = [_to_lc(d) for d in documents]
            ids = [d.doc_id or str(uuid4()) for d in documents]  # <-- ensure stable IDs
            self.db.add_documents(lc_docs, ids=ids)
            # optional but nice to have:
            if hasattr(self.db, "persist"):
                self.db.persist()
        except Exception as e:
            raise VectorStoreError(f"Chroma add_documents failed: {e}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,  # no hybrid search here; ignored
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        where = normalize(filters)  # Chroma needs several keys under $and
        where = _where(where) if where else None
        try:
            results = self.db.similarity_search_by_vector(
                embedding=query_embedding,
                k=k,
                filter=where,  # maps to Chroma's `where`
            )
            return [_from_lc(r, None) for r in results]
        except Exception as e:
            raise VectorStoreError(f"Chroma similarity_search failed: {e}") from e

    def delete_documents(self, document_ids: List[str]) -> None:
        try:
            self.db.delete(ids=document_ids)
            if hasattr(self.db, "persist"):
                self.db.persist()
        except Exception as e:
            raise VectorStoreError(f"Chroma delete_documents failed: {e}") from e

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        keep = set(keep_ids)
        try:
            stale = [i for i in self.db.get(where={"source": source}, include=[])["ids"] if i not in keep]
        except Exception as e:
            raise VectorStoreError(f"Chroma delete_source failed: {e}") from e
        for start in range(0, len(stale), 1000):  # Chroma limits how many IDs one call may take
            self.delete_documents(stale[start:start + 1000])
        return len(stale)

    def clear(self) -> None:
        """Optional hook used by pipeline.purge_vector_store()."""
        try:
            # Drop and recreate the collection. (chromadb 1.x rejects
            # delete(where={}), which this used to call.)
            self.db.reset_collection()
        except Exception as e:
            raise VectorStoreError(f"Chroma clear failed: {e}") from e

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            count = None
            if hasattr(self.db, "_collection"):
                count = self.db._collection.count()
            return {
                "collection": self.collection_name,
                "persist_directory": self.persist_directory,
                "count": count,
            }
        except Exception:
            return {
                "collection": self.collection_name,
                "persist_directory": self.persist_directory,
                "count": None,
            }
