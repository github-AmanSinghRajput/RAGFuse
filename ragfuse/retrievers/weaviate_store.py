from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from weaviate import Client, AuthApiKey
from weaviate.exceptions import WeaviateBaseError

from ..interfaces import VectorStore
from ..models import Document, VectorStoreError


def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    We store three simple properties:
      - text: the chunk string (set during upsert)
      - source: string
      - chunk_index: int
    """
    clean: Dict[str, Any] = {}
    if not meta:
        return clean
    src = meta.get("source")
    if isinstance(src, str):
        clean["source"] = src
    ci = meta.get("chunk_index")
    if isinstance(ci, int):
        clean["chunk_index"] = ci
    return clean


def _build_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Translate a minimal filter dict to a Weaviate `where` object.

    Supported shapes:
      - {"source": "docs/sample.txt"}
      - {"source": {"in": ["a", "b"]}}
      - {"chunk_index": 0}

    Returns a dict usable in .with_where(...) or None.
    """
    if not filters:
        return None

    # special keys (we don't send them to where)
    special = {"query_text"}
    simple = {k: v for k, v in filters.items() if k not in special}
    if not simple:
        return None

    clauses: List[Dict[str, Any]] = []
    for key, val in simple.items():
        if isinstance(val, dict) and "in" in val and isinstance(val["in"], list):
            clauses.append(
                {
                    "path": [key],
                    "operator": "ContainsAny",
                    "valueTextArray": [str(x) for x in val["in"]],
                }
            )
        elif isinstance(val, (str, int, float, bool)):
            node: Dict[str, Any] = {"path": [key]}
            if isinstance(val, str):
                node.update({"operator": "Equal", "valueText": val})
            elif isinstance(val, bool):
                node.update({"operator": "Equal", "valueBoolean": val})
            elif isinstance(val, int):
                node.update({"operator": "Equal", "valueInt": val})
            else:
                node.update({"operator": "Equal", "valueNumber": float(val)})
            clauses.append(node)
        # else: ignore unsupported types

    if not clauses:
        return None

    if len(clauses) == 1:
        return clauses[0]
    return {"operator": "And", "operands": clauses}


class WeaviateStore(VectorStore):
    """
    Weaviate adapter (BYO vectors).
    - Auto-creates the class with `vectorizer: "none"`.
    - Supports pure vector and hybrid (BM25+vector) search.
      To trigger hybrid, pass filters={"query_text": "<raw user query>"}.
    """

    def __init__(
        self,
        url: str,
        api_key: Optional[str],
        class_name: str = "RAGFuseDoc",
        metric: str = "cosine",   # cosine | dot | l2-squared
        batch_size: int = 64,
    ) -> None:
        try:
            auth = AuthApiKey(api_key) if api_key else None
            self.client = Client(url=url, auth_client_secret=auth)
        except Exception as e:
            raise VectorStoreError(f"Weaviate client init failed: {e}") from e

        self.class_name = class_name
        self.metric = metric
        self.batch_size = batch_size
        self.supports_hybrid = True  # 👈 let callers know we can do BM25+vector
        self._ensure_class()

    def _ensure_class(self) -> None:
        try:
            schema = self.client.schema.get()
            classes = {c["class"] for c in schema.get("classes", [])}
            if self.class_name in classes:
                return

            class_obj = {
                "class": self.class_name,
                "description": "RAGFuse chunk storage (BYO vectors)",
                "vectorizer": "none",  # we provide embeddings ourselves
                "vectorIndexType": "hnsw",
                "vectorIndexConfig": {
                    "distance": self.metric,  # "cosine" | "dot" | "l2-squared"
                },
                "invertedIndexConfig": {"bm25": {"b": 0.75, "k1": 1.2}},
                "properties": [
                    {"name": "text", "dataType": ["text"]},
                    {"name": "source", "dataType": ["text"]},
                    {"name": "chunk_index", "dataType": ["int"]},
                ],
            }
            self.client.schema.create_class(class_obj)
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate ensure schema failed: {e}") from e
        except Exception as e:
            raise VectorStoreError(f"Weaviate ensure schema unexpected error: {e}") from e

    # ---------- VectorStore interface ----------

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        if len(documents) != len(embeddings):
            raise VectorStoreError("documents and embeddings lengths do not match")
        try:
            self.client.batch.configure(batch_size=self.batch_size, dynamic=True)
            with self.client.batch as batch:
                for doc, vec in zip(documents, embeddings):
                    props = _sanitize_metadata(doc.metadata or {})
                    props["text"] = doc.content  # for BM25/hybrid
                    batch.add_data_object(
                        data_object=props,
                        class_name=self.class_name,
                        uuid=doc.doc_id or str(uuid4()),
                        vector=vec,  # BYO vector
                    )
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate upsert failed: {e}") from e
        except Exception as e:
            raise VectorStoreError(f"Weaviate upsert unexpected error: {e}") from e

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """
        - Pure vector: default (nearVector)
        - Hybrid: pass filters={"query_text": "<user query>"} to use BM25+vector.
        Mapping distance->score:
          - cosine: score = 1 - distance
          - dot:    score = distance
          - l2:     score = -distance
        """
        filters = filters or {}

        try:
            query_text = (filters or {}).get("query_text")
            where_clause = _build_where(filters)

            if query_text:
                q = (
                    self.client.query
                    .get(self.class_name, ["text", "source", "chunk_index"])
                    .with_hybrid(query=query_text, vector=query_embedding, alpha=0.5)
                    .with_limit(k)
                    .with_additional(["distance", "score", "id"])   # <-- add "score"
                )
            else:
                q = (
                    self.client.query
                    .get(self.class_name, ["text", "source", "chunk_index"])
                    .with_near_vector({"vector": query_embedding})
                    .with_limit(k)
                    .with_additional(["distance", "score", "id"])   # <-- add "score"
                )

            if where_clause:
                q = q.with_where(where_clause)

            res = q.do()
            items = res.get("data", {}).get("Get", {}).get(self.class_name, []) or []

            out: List[Tuple[Document, float]] = []
            for it in items:
                text = it.get("text", "")
                meta: Dict[str, Any] = {}
                if isinstance(it.get("source"), str):
                    meta["source"] = it["source"]
                if isinstance(it.get("chunk_index"), int):
                    meta["chunk_index"] = it["chunk_index"]

                add = it.get("_additional", {}) or {}
                _id = add.get("id")

                dist_raw = add.get("distance", None)
                score_raw = add.get("score", None)   # present in hybrid

                # Normalize to "score" where higher = better
                if dist_raw is not None:
                    dist = float(dist_raw)
                    if self.metric == "cosine":
                        score = 1.0 - dist
                    elif self.metric == "dot":
                        score = float(dist)
                    else:  # l2-squared
                        score = -float(dist)
                elif score_raw is not None:
                    # Hybrid: Weaviate returns a relevance "score" in [0,1] (higher=better)
                    score = float(score_raw)
                else:
                    score = 0.0  # ultra defensive fallback

                doc = Document(content=text, metadata=meta, doc_id=_id, source=meta.get("source"))
                out.append((doc, score))
            return out

        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate query failed: {e}") from e
        except Exception as e:
            raise VectorStoreError(f"Weaviate query unexpected error: {e}") from e

    def delete_documents(self, document_ids: List[str]) -> None:
        try:
            for uid in document_ids:
                self.client.data_object.delete(uuid=uid, class_name=self.class_name)
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate delete failed: {e}") from e
        except Exception as e:
            raise VectorStoreError(f"Weaviate delete unexpected error: {e}") from e

    # Optional method, used by CLI/API "purge"
    def purge_all(self) -> None:
        """Dangerous: drop and recreate the class so collection remains usable."""
        try:
            self.client.schema.delete_class(self.class_name)
        except WeaviateBaseError:
            # ignore if class does not exist
            pass
        # Recreate the class to keep store operational after purge
        self._ensure_class()
            # ignore if missing
            pass
        finally:
            self._ensure_class()

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            agg = (
                self.client.query
                .aggregate(self.class_name)
                .with_meta_count()
                .do()
            )
            count = (
                agg.get("data", {})
                .get("Aggregate", {})
                .get(self.class_name, [{}])[0]
                .get("meta", {})
                .get("count", 0)
            )
            return {"class": self.class_name, "count": count, "metric": self.metric}
        except Exception:
            return {"class": self.class_name, "count": None, "metric": self.metric}
