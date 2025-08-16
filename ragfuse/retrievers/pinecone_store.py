from __future__ import annotations

import os
from uuid import uuid4
from typing import Any, Dict, List, List, Tuple

from pinecone import Pinecone, ServerlessSpec

from ..interfaces import VectorStore
from ..models import Document, VectorStoreError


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
        else:
            # ignore anything else (dicts, lists of non-strings, etc.)
            continue
    return clean


class PineconeStore(VectorStore):
    """
    Minimal Pinecone adapter that matches RAGFuse's VectorStore interface.
    - Uses Pinecone v3 client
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
        existing = {i["name"] for i in self.pc.list_indexes()}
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
                meta = dict(doc.metadata or {})
                # include text + source for debugging / traceability
                meta["text"] = doc.content
                if doc.source is not None:
                    meta["source"] = doc.source
                if doc.chunk_index is not None:
                    meta["chunk_index"] = int(doc.chunk_index)

                meta = _sanitize_metadata(meta)

                vectors.append(
                    {
                        "id": doc.doc_id or str(uuid4()),
                        "values": emb,
                        "metadata": meta,
                    }
                )

            # Upsert to the configured namespace
            self.index.upsert(vectors=vectors, namespace=self.namespace)

        except Exception as e:
            raise VectorStoreError(f"Pinecone upsert failed: {e}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        res = self.index.query(
            vector=query_embedding,
            top_k=int(k),
            include_metadata=True,
            namespace=self.namespace,
            filter=filters,
        )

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
        self.index.delete(ids=document_ids, namespace=self.namespace)

    def get_collection_stats(self) -> Dict[str, Any]:
        stats = self.index.describe_index_stats()
        return {
            "index_name": self.index_name,
            "namespace": self.namespace,
            "dimension": self.dimension,
            "total_vector_count": stats.get("total_vector_count"),
            "namespaces": list((stats.get("namespaces") or {}).keys()),
        }
