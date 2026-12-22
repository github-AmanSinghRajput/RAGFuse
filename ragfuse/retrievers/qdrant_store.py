# ragfuse/retrievers/qdrant_store.py
"""
Qdrant vector store, on the official `qdrant-client`.

Two modes:
- a Qdrant server (Docker, or Qdrant Cloud with an API key) when a URL is given;
- otherwise an embedded store in a local folder (default ./qdrant_db), with no
  server to run. Embedded mode allows one process at a time.

Filters use RAGFuse's shared filter language (ragfuse.filters) and are
translated to Qdrant's must / should / must_not conditions.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from typing import Any, Collection, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient, models

from ..filters import RANGES, normalize
from ..interfaces import VectorStore
from ..models import Document, VectorStoreError

logger = logging.getLogger(__name__)

DEFAULT_PATH = "./qdrant_db"
# Qdrant point IDs must be UUIDs or integers; other doc IDs map to a stable uuid5.
ID_NAMESPACE = uuid.UUID("a3c1e0f2-7b4d-4e59-8c21-5f6d9b0e3a74")
TEXT_KEY = "text"
ID_KEY = "_ragfuse_id"  # the caller's doc_id, returned unchanged on search


def point_id(doc_id: str) -> str:
    """The Qdrant point ID for a RAGFuse doc_id: the UUID itself, or a stable uuid5 of it."""
    try:
        return str(uuid.UUID(str(doc_id)))
    except ValueError:
        return str(uuid.uuid5(ID_NAMESPACE, str(doc_id)))


def _equals(key: str, value: Any) -> Any:
    # A range, because Qdrant's exact match knows no floats and tells 2 from 2.0. Ranges
    # compare as floats, so whole numbers too long for a float keep the exact match.
    if isinstance(value, float) or (type(value) is int and abs(value) <= 2**53):
        return models.FieldCondition(key=key, range=models.Range(gte=value, lte=value))
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _any_of(key: str, values: List[Any]) -> Any:
    if all(isinstance(v, str) for v in values):
        return models.FieldCondition(key=key, match=models.MatchAny(any=values))
    return models.Filter(should=[_equals(key, v) for v in values])


def _condition(f: Dict[str, Any]) -> Any:
    ((key, value),) = f.items()
    if key == "$and":
        return models.Filter(must=[_condition(part) for part in value])
    if key == "$or":
        return models.Filter(should=[_condition(part) for part in value])
    ((op, operand),) = value.items()
    if op == "$eq":
        return _equals(key, operand)
    if op == "$ne":
        return models.Filter(must_not=[_equals(key, operand)])
    if op in RANGES:
        return models.FieldCondition(key=key, range=models.Range(**{op[1:]: operand}))
    if op == "$in":
        return _any_of(key, operand)
    return models.Filter(must_not=[_any_of(key, operand)])  # $nin


def to_qdrant_filter(filters: Optional[Dict[str, Any]]) -> Optional[models.Filter]:
    """Translate a RAGFuse filter into a Qdrant Filter (None for no filter)."""
    f = normalize(filters)
    if f is None:
        return None
    cond = _condition(f)
    return cond if isinstance(cond, models.Filter) else models.Filter(must=[cond])


def _folder_in_use(folder: str) -> bool:
    """True if another Qdrant client holds this embedded folder's lock (same lock qdrant-client takes)."""
    lock_path = os.path.join(folder, ".lock")
    if not os.path.exists(lock_path):
        return False
    import portalocker  # qdrant-client's own dependency; it imports it lazily too

    with open(lock_path, "r+") as lock_file:
        try:
            portalocker.lock(lock_file, portalocker.LockFlags.EXCLUSIVE | portalocker.LockFlags.NON_BLOCKING)
        except portalocker.exceptions.LockException:
            return True
        portalocker.unlock(lock_file)
    return False


def _storable(key: str, value: Any) -> bool:
    if value is None:
        return False
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        logger.warning("Qdrant: metadata field %r skipped; its value is not JSON (%s).", key, type(value).__name__)
        return False


class QdrantStore(VectorStore):
    supports_hybrid = False

    def __init__(
        self,
        *,
        collection_name: str = "default",
        dimension: int,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        path: Optional[str] = None,
        batch_size: int = 128,
    ) -> None:
        self.collection_name = collection_name
        self.dimension = int(dimension)
        self.batch_size = int(batch_size)
        self.url = url
        self.location = url or os.path.abspath(path or DEFAULT_PATH)
        self.client: Optional[QdrantClient] = None
        busy = VectorStoreError(
            f"The local Qdrant folder {self.location} is open in another process. "
            "Embedded mode allows one at a time. For `ragfuse serve` or several processes, "
            "run a Qdrant server and set RAGFUSE_VECTOR_STORE_QDRANT_URL."
        )
        # Checked first: a client that fails to take the lock leaves its lock file open.
        if not url and _folder_in_use(self.location):
            raise busy
        try:
            if url:
                options: Dict[str, Any] = {"url": url}
                if api_key:
                    options["api_key"] = api_key
                self.client = QdrantClient(**options)
            else:
                os.makedirs(self.location, exist_ok=True)
                self.client = QdrantClient(path=self.location)
        except RuntimeError as e:
            if "already accessed" in str(e):  # lost a race with another process
                raise busy from e
            raise VectorStoreError(f"Could not open Qdrant at {self.location}: {e}") from e
        try:
            self._ensure_collection()
        except Exception:
            self.close()  # release the folder lock in embedded mode
            raise

    # ---------- setup ----------

    def _ensure_collection(self) -> None:
        name = self.collection_name
        try:
            if not self.client.collection_exists(name):
                try:
                    self.client.create_collection(
                        name,
                        vectors_config=models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
                    )
                except Exception:
                    if not self.client.collection_exists(name):  # another process may have created it
                        raise
                if self.url:  # payload indexes only take effect on a server
                    self.client.create_payload_index(name, "source", models.PayloadSchemaType.KEYWORD)
                    self.client.create_payload_index(name, "chunk_index", models.PayloadSchemaType.INTEGER)
            vectors = self.client.get_collection(name).config.params.vectors
        except Exception as e:
            raise VectorStoreError(
                f"Could not reach Qdrant at {self.location}: {e}. Check that the server is running "
                "and, for Qdrant Cloud, RAGFUSE_VECTOR_STORE_QDRANT_API_KEY."
                if self.url else f"Could not open the Qdrant collection {name!r} in {self.location}: {e}"
            ) from e
        size = getattr(vectors, "size", None)
        if size is None:
            raise VectorStoreError(
                f"Qdrant collection {name!r} uses named vectors; RAGFuse needs one unnamed vector. "
                "Use another collection (RAGFUSE_VECTOR_STORE_COLLECTION)."
            )
        if int(size) != self.dimension:
            raise VectorStoreError(
                f"The embedding model makes {self.dimension}-dimension vectors, but Qdrant collection "
                f"{name!r} holds {size}-dimension ones. Use another collection "
                "(RAGFUSE_VECTOR_STORE_COLLECTION) or the embedding model it was built with."
            )

    # ---------- VectorStore interface ----------

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        if len(documents) != len(embeddings):
            raise VectorStoreError(f"{len(documents)} documents but {len(embeddings)} embeddings.")
        points = []
        for doc, vector in zip(documents, embeddings):
            if len(vector) != self.dimension:
                raise VectorStoreError(
                    f"An embedding has {len(vector)} dimensions; collection {self.collection_name!r} needs {self.dimension}."
                )
            doc_id = doc.doc_id or str(uuid.uuid4())
            payload = {k: v for k, v in (doc.metadata or {}).items() if _storable(k, v)}
            if doc.source is not None:
                payload["source"] = doc.source
            if doc.chunk_index is not None:
                payload["chunk_index"] = int(doc.chunk_index)
            payload[TEXT_KEY] = doc.content
            payload[ID_KEY] = doc_id
            points.append(models.PointStruct(id=point_id(doc_id), vector=[float(x) for x in vector], payload=payload))
        try:
            for start in range(0, len(points), self.batch_size):
                self.client.upsert(self.collection_name, points=points[start:start + self.batch_size], wait=True)
        except Exception as e:
            raise VectorStoreError(f"Qdrant upsert failed: {e}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,  # no hybrid search here; ignored
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        query_filter = to_qdrant_filter(filters)
        try:
            res = self.client.query_points(
                self.collection_name,
                query=[float(x) for x in query_embedding],
                limit=int(k),
                query_filter=query_filter,
                with_payload=True,
            )
        except Exception as e:
            raise VectorStoreError(f"Qdrant query failed: {e}") from e

        out: List[Tuple[Document, float]] = []
        for point in res.points:
            payload = dict(point.payload or {})
            text = payload.pop(TEXT_KEY, "")
            doc_id = payload.pop(ID_KEY, str(point.id))
            doc = Document(
                content=text,
                metadata=payload,
                doc_id=doc_id,
                source=payload.get("source"),
                chunk_index=payload.get("chunk_index"),
            )
            out.append((doc, float(point.score)))
        return out

    def delete_documents(self, document_ids: List[str]) -> None:
        if not document_ids:
            return
        try:
            self.client.delete(
                self.collection_name,
                points_selector=models.PointIdsList(points=[point_id(i) for i in document_ids]),
                wait=True,
            )
        except Exception as e:
            raise VectorStoreError(f"Qdrant delete failed: {e}") from e

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        stale = models.Filter(
            must=[_equals("source", source)],
            must_not=[models.HasIdCondition(has_id=[point_id(i) for i in keep_ids])],
        )
        try:
            count = self.client.count(self.collection_name, count_filter=stale, exact=True).count
            if count:
                self.client.delete(self.collection_name, points_selector=models.FilterSelector(filter=stale), wait=True)
        except Exception as e:
            raise VectorStoreError(f"Qdrant delete failed: {e}") from e
        return count

    def purge_all(self) -> None:
        """Delete every chunk in the collection (the collection itself is recreated empty)."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception as e:
            raise VectorStoreError(f"Qdrant purge failed: {e}") from e
        self._ensure_collection()

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            count = self.client.count(self.collection_name, exact=True).count
        except Exception as e:
            raise VectorStoreError(f"Qdrant count failed: {e}") from e
        return {
            "collection": self.collection_name,
            "count": count,
            "dimension": self.dimension,
            "mode": "server" if self.url else "local",
            "location": self.location,
        }

    def close(self) -> None:
        client, self.client = self.client, None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()
