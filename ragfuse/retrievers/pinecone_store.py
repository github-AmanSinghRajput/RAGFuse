from __future__ import annotations

import logging
import os
from uuid import uuid4
from typing import Any, Collection, Dict, List, Optional, Tuple

from pinecone import Pinecone, ServerlessSpec

from ..interfaces import VectorStore
from ..filters import normalize
from ..models import Document, VectorStoreError


logger = logging.getLogger(__name__)

_MAX_TOP_K = 10_000  # Pinecone's limit for one query
_MAX_DELETE = 1_000  # and for one delete by ID


def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pinecone metadata must be: str | int | float | bool | list[str].
    - Drop None
    - Drop unsupported types
    """
    clean: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif isinstance(v, list) and all(isinstance(x, str) for x in v):
            clean[k] = v
        # ignore anything else
    return clean


class PineconeStore(VectorStore):
    """
    Minimal Pinecone adapter that matches RAGFuse's VectorStore interface.
    - Uses the `pinecone` client (v5 and later)
    - Stores the original text in metadata under key 'text'
    - Returns (Document, score) tuples for similarity_search
    """

    def __init__(
        self,
        *,
        api_key: Optional[str],
        index_name: str = "ragfuse",
        dimension: int = 384,
        namespace: Optional[str] = "default",
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1",
    ):
        key = (
            api_key
            or os.getenv("RAGFUSE_VECTOR_STORE_PINECONE_API_KEY")
            or os.getenv("PINECONE_API_KEY")
        )
        if not key:
            raise VectorStoreError(
                "Pinecone API key missing. Set RAGFUSE_VECTOR_STORE_PINECONE_API_KEY or PINECONE_API_KEY."
            )

        self.pc = Pinecone(api_key=key)
        self.index_name = index_name
        self.dimension = int(dimension)
        self.namespace = namespace or "default"
        self.metric = metric
        self.cloud = cloud
        self.region = region

        # Ensure index exists
        existing = set(self.pc.list_indexes().names())
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )

        self.index = self.pc.Index(self.index_name)

    # ---------- VectorStore interface ----------

    def add_documents(
        self, documents: List[Document], embeddings: List[List[float]]
    ) -> None:
        try:
            if len(documents) != len(embeddings):
                raise VectorStoreError("documents and embeddings lengths do not match")

            vectors = []
            for doc, emb in zip(documents, embeddings):
                if len(emb) != self.dimension:  # helpful guard
                    raise VectorStoreError(
                        f"Embedding dim {len(emb)} != index dim {self.dimension} for id={doc.doc_id or '[new]'}"
                    )

                meta = dict(doc.metadata or {})
                meta["text"] = doc.content
                if doc.source is not None:
                    meta["source"] = doc.source
                if getattr(doc, "chunk_index", None) is not None:
                    meta["chunk_index"] = int(doc.chunk_index)

                meta = _sanitize_metadata(meta)

                vectors.append(
                    {
                        "id": doc.doc_id or str(uuid4()),
                        "values": emb,
                        "metadata": meta,
                    }
                )

            self.index.upsert(vectors=vectors, namespace=self.namespace)

        except Exception as e:
            raise VectorStoreError(f"Pinecone upsert failed: {e}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,  # no hybrid search here; ignored
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        try:
            res = self.index.query(
                vector=query_embedding,
                top_k=int(k),
                include_metadata=True,
                include_values=False,  # explicit, saves payload
                namespace=self.namespace,
                filter=normalize(filters),
            )
        except Exception as e:
            raise VectorStoreError(f"Pinecone query failed: {e}") from e

        out: List[Tuple[Document, float]] = []
        for m in res.matches or []:
            md = m.metadata or {}
            doc = Document(
                content=md.get("text", ""),
                metadata=md,
                doc_id=m.id,
                source=md.get("source"),
                chunk_index=md.get("chunk_index"),
            )
            out.append((doc, float(m.score)))
        return out

    def delete_documents(self, document_ids: List[str]) -> None:
        if not document_ids:
            return
        try:
            self.index.delete(ids=document_ids, namespace=self.namespace)
        except Exception as e:
            raise VectorStoreError(f"Pinecone delete failed: {e}") from e

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        # Pinecone can't exclude IDs from a delete, so look the source's IDs up first.
        try:
            res = self.index.query(
                vector=[1.0] + [0.0] * (self.dimension - 1),  # any direction; the filter does the work
                top_k=_MAX_TOP_K,
                include_metadata=False,
                include_values=False,
                namespace=self.namespace,
                filter={"source": {"$eq": source}},
            )
            keep = set(keep_ids)
            if len(res.matches or []) == _MAX_TOP_K:
                logger.warning("Pinecone: %s has over %d chunks; old ones beyond that may remain.", source, _MAX_TOP_K)
            stale = [m.id for m in res.matches or [] if m.id not in keep]
        except Exception as e:
            raise VectorStoreError(f"Pinecone delete_source failed: {e}") from e
        for start in range(0, len(stale), _MAX_DELETE):
            self.delete_documents(stale[start:start + _MAX_DELETE])
        return len(stale)

    def purge_namespace(self) -> None:
        """Dangerous: delete all vectors in the current namespace."""
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
        except Exception as e:
            raise VectorStoreError(f"Pinecone purge failed: {e}") from e

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            stats = self.index.describe_index_stats()
            return {
                "index_name": self.index_name,
                "namespace": self.namespace,
                "dimension": self.dimension,
                "total_vector_count": stats.get("total_vector_count"),
                "namespaces": list((stats.get("namespaces") or {}).keys()),
            }
        except Exception:
            return {
                "index_name": self.index_name,
                "namespace": self.namespace,
                "dimension": self.dimension,
                "total_vector_count": None,
                "namespaces": [],
            }
