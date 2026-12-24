# ragfuse/retrievers/weaviate_store.py
"""
Weaviate vector store on the v4 Python client (collections API, HTTP + gRPC).

RAGFuse makes the embeddings and hands Weaviate the vectors ("self-provided"),
so the embedding model stays swappable. Each RAGFuse collection is one Weaviate
collection named ``RAGFuse_<collection>``. Collections written by RAGFuse 1.0
use the same names and properties and keep working.
"""
from __future__ import annotations

import logging
import math
import re
import uuid
import warnings
from typing import Any, Collection, Dict, List, Mapping, Optional, Set, Tuple, Union
from urllib.parse import urlparse

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization, VectorDistances
from weaviate.classes.data import DataObject
from weaviate.classes.init import AdditionalConfig, Auth, Timeout
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery
from weaviate.exceptions import WeaviateBaseError

from ..filters import MEMBERSHIP, RANGES, normalize
from ..interfaces import VectorStore
from ..models import CollectionNameError, Document, VectorStoreError

logger = logging.getLogger("ragfuse.weaviate")

DEFAULT_GRPC_PORT = 50051
DEFAULT_ALPHA = 0.5
CLOUD_SUFFIXES = (".weaviate.cloud", ".weaviate.network")
# Stable ids for chunks whose doc_id is not already a UUID.
RAGFUSE_NAMESPACE = uuid.UUID("6f1d3a52-5b7e-4c1a-9a0e-2c4b8f7d9e10")

_METRICS = {
    "cosine": VectorDistances.COSINE,
    "dot": VectorDistances.DOT,
    "l2-squared": VectorDistances.L2_SQUARED,
}
_PROPERTY_NAME = re.compile(r"^[_A-Za-z][_0-9A-Za-z]*$")
_RESERVED = {"text", "id", "_id", "vector", "_additional"}
_TEXT_TYPES = (DataType.TEXT, DataType.TEXT_ARRAY)
_BASE_PROPERTIES = (
    # The chunk itself: split into words, searched by keyword in hybrid search.
    Property(name="text", data_type=DataType.TEXT, tokenization=Tokenization.WORD),
    Property(name="source", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
    Property(name="chunk_index", data_type=DataType.INT),
)
_OPERATORS = {
    "$eq": "equal",
    "$ne": "not_equal",
    "$gt": "greater_than",
    "$gte": "greater_or_equal",
    "$lt": "less_than",
    "$lte": "less_or_equal",
    "$in": "contains_any",
}
_COMPARABLE = {
    DataType.TEXT: str,
    DataType.TEXT_ARRAY: str,
    DataType.INT: (int, float),
    DataType.NUMBER: (int, float),
    DataType.BOOL: bool,
}
# The collection's description records the name it was made for: "team-a" and "team_a"
# both become RAGFuse_team_a, because Weaviate names can't hold '-'.
_DESCRIPTION = "RAGFuse chunks (vectors made by RAGFuse)"
_MADE_FOR = re.compile(r" for collection '(.+)'$")
_MAX_RESULTS = 10_000  # Weaviate's default QUERY_MAXIMUM_RESULTS
_DELETE_BATCH = 1_000
_warned: Set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


# ---------------------------------------------------------------- helpers

def weaviate_collection_name(collection: str, override: Optional[str] = None) -> str:
    """``RAGFuse_<collection>`` with '-' as '_' (Weaviate names allow letters, digits and '_')."""
    if override:
        return override
    return "RAGFuse_" + collection.replace("-", "_")


def connect(
    url: str,
    api_key: Optional[str] = None,
    grpc_host: Optional[str] = None,
    grpc_port: Optional[int] = None,
) -> "weaviate.WeaviateClient":
    """
    Open a v4 client. ``*.weaviate.cloud`` URLs go to Weaviate Cloud; any other
    URL is a self-hosted server reached over HTTP plus gRPC (default port 50051).
    """
    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise VectorStoreError(
            "Weaviate URL must look like http://localhost:8080 or "
            f"https://<cluster>.weaviate.cloud, got {url!r}."
        )
    auth = Auth.api_key(api_key) if api_key else None
    timeouts = AdditionalConfig(timeout=Timeout(init=10, query=60, insert=120))

    if parsed.hostname.endswith(CLOUD_SUFFIXES):
        if auth is None:
            raise VectorStoreError(
                "Weaviate Cloud needs an API key: set RAGFUSE_VECTOR_STORE_WEAVIATE_API_KEY."
            )
        try:
            return weaviate.connect_to_weaviate_cloud(
                cluster_url=url, auth_credentials=auth, additional_config=timeouts
            )
        except Exception as e:
            raise VectorStoreError(f"Could not connect to Weaviate Cloud at {url}: {e}") from e

    secure = parsed.scheme == "https"
    g_host = grpc_host or parsed.hostname
    g_port = grpc_port or DEFAULT_GRPC_PORT
    try:
        return weaviate.connect_to_custom(
            http_host=parsed.hostname,
            http_port=parsed.port or (443 if secure else 80),
            http_secure=secure,
            grpc_host=g_host,
            grpc_port=g_port,
            grpc_secure=secure,
            auth_credentials=auth,
            additional_config=timeouts,
        )
    except Exception as e:
        raise VectorStoreError(
            f"Could not connect to Weaviate at {url} (gRPC {g_host}:{g_port}). "
            "Check that the server is running and that both its HTTP port and its "
            f"gRPC port are reachable. Details: {e}"
        ) from e


def infer_data_type(value: Any) -> Optional[DataType]:
    """The Weaviate type for a metadata value, or None when it can't be stored."""
    if isinstance(value, bool):  # before int: True is an int in Python
        return DataType.BOOL
    if isinstance(value, (int, float)):
        # Never INT: a field keeps the type of its first value, and an INT field refuses
        # the decimals that may follow. read_value turns whole numbers back.
        return DataType.NUMBER
    if isinstance(value, str):
        return DataType.TEXT
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return DataType.TEXT_ARRAY
    return None


def read_value(value: Any) -> Any:
    """A stored value as it went in: 2020, which a decimal field returns as 2020.0."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**63:
        return int(value)
    return value


def property_name(key: str) -> str:
    """The name Weaviate stores a field under: it lowercases the first letter (Author -> author)."""
    return key[:1].lower() + key[1:]


def storable_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    The metadata Weaviate can store, keyed by Weaviate property name.
    Other fields are skipped, with one warning per field.
    """
    out: Dict[str, Any] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if not isinstance(key, str) or not _PROPERTY_NAME.match(key) or property_name(key) in _RESERVED:
            _warn_once(f"name:{key}", f"Weaviate: metadata field {key!r} can't be a Weaviate property name; skipped.")
            continue
        if infer_data_type(value) is None:
            _warn_once(
                f"type:{key}",
                f"Weaviate: metadata field {key!r} is not text, a number, a boolean or a list of text; skipped.",
            )
            continue
        out[property_name(key)] = value
    return out


def to_weaviate_filter(normalized: Optional[Dict[str, Any]]):
    """Translate a filter from ``ragfuse.filters.normalize`` into a Weaviate filter."""
    if not normalized:
        return None
    ((key, value),) = normalized.items()
    if key == "$and":
        return Filter.all_of([to_weaviate_filter(c) for c in value])
    if key == "$or":
        return Filter.any_of([to_weaviate_filter(c) for c in value])
    ((op, arg),) = value.items()
    field = property_name(key)
    if op == "$nin":  # contains_none needs Weaviate 1.33
        unequal = [Filter.by_property(field).not_equal(v) for v in arg]
        return unequal[0] if len(unequal) == 1 else Filter.all_of(unequal)
    return getattr(Filter.by_property(field), _OPERATORS[op])(arg)


def _comparable(value: Any, data_type: DataType) -> bool:
    if data_type is DataType.INT and isinstance(value, float) and not value.is_integer():
        return False
    expected = _COMPARABLE.get(data_type)
    if expected is None:  # a type RAGFuse doesn't create, such as date: let Weaviate decide
        return True
    return isinstance(value, expected) and isinstance(value, bool) == (expected is bool)


def prune_filter(normalized: Dict[str, Any], properties: Mapping[str, DataType]) -> Union[bool, Dict[str, Any]]:
    """
    Settle the conditions Weaviate would reject: those on a field the collection
    doesn't have, or comparing it with another type. As on the other stores, no
    chunk equals such a value ($eq, $in and ranges are false) and every chunk
    differs from it ($ne and $nin are true). Returns what is left of the filter,
    or True / False when nothing is.
    """
    ((key, value),) = normalized.items()
    if key in ("$and", "$or"):
        decisive = key == "$or"  # one True settles an $or, one False settles an $and
        kept = []
        for child in value:
            pruned = prune_filter(child, properties)
            if pruned is decisive:
                return decisive
            if not isinstance(pruned, bool):
                kept.append(pruned)
        if not kept:
            return not decisive
        return kept[0] if len(kept) == 1 else {key: kept}
    ((op, operand),) = value.items()
    data_type = properties.get(property_name(key))
    if op in RANGES and data_type is DataType.INT:  # Weaviate takes no 2.5 here; > 2.5 means >= 3
        if isinstance(operand, float) and not operand.is_integer():
            up = op in ("$gt", "$gte")
            op, operand = ("$gte", math.ceil(operand)) if up else ("$lte", math.floor(operand))
    values = operand if op in MEMBERSHIP else [operand]
    usable = [v for v in values if data_type is not None and _comparable(v, data_type)]
    if not usable:
        return op in ("$ne", "$nin")
    if data_type is DataType.NUMBER:  # the client picks a list's type from its first value
        usable = [float(v) for v in usable]
    return {key: {op: usable if op in MEMBERSHIP else usable[0]}}


def filter_fields(normalized: Optional[Dict[str, Any]]) -> Set[str]:
    """Every metadata field a normalized filter names."""
    if not normalized:
        return set()
    ((key, value),) = normalized.items()
    if key in ("$and", "$or"):
        return set().union(*(filter_fields(c) for c in value))
    return {property_name(key)}


def score_from_distance(metric: str, distance: float) -> float:
    """Turn a Weaviate distance into a score where higher means more similar."""
    if metric == "cosine":
        return 1.0 - distance
    if metric in ("dot", "l2-squared"):
        # Weaviate's dot "distance" is the negative dot product; l2 grows with distance.
        return -distance
    raise ValueError(f"Unknown distance metric {metric!r}; use cosine, dot or l2-squared.")


def object_uuid(doc_id: Optional[str]) -> str:
    """Keep UUID ids, map any other id to a stable uuid5, and make a new one when there is none."""
    if doc_id is None:
        return str(uuid.uuid4())
    try:
        return str(uuid.UUID(str(doc_id)))
    except ValueError:
        return str(uuid.uuid5(RAGFUSE_NAMESPACE, str(doc_id)))


def _fits(value: Any, data_type: DataType) -> bool:
    if data_type == DataType.INT:  # chunk_index, and number fields made by RAGFuse 1.2 or earlier
        return isinstance(value, int) and not isinstance(value, bool)
    return infer_data_type(value) == data_type


# ---------------------------------------------------------------- store

class WeaviateStore(VectorStore):
    """
    Weaviate adapter (you bring the vectors) with hybrid search.

    Give ``similarity_search`` a ``query_text`` for hybrid (keywords + meaning)
    search; ``alpha`` sets the balance: 0 = keywords only, 1 = meaning only.
    """

    supports_hybrid = True

    def __init__(
        self,
        url: str,
        api_key: Optional[str] = None,
        collection_name: str = "RAGFuse_default",
        metric: str = "cosine",
        batch_size: int = 64,
        grpc_host: Optional[str] = None,
        grpc_port: Optional[int] = None,
        class_name: Optional[str] = None,
        made_for: Optional[str] = None,
    ) -> None:
        if class_name is not None:  # the 1.0 name for collection_name
            warnings.warn(
                "WeaviateStore(class_name=...) is deprecated; use collection_name=...",
                DeprecationWarning,
                stacklevel=2,
            )
            collection_name = class_name
        if metric not in _METRICS:
            raise VectorStoreError(f"Unknown distance metric {metric!r}; use cosine, dot or l2-squared.")
        self.collection_name = collection_name
        self.made_for = made_for  # the collection name as the user spells it
        self.metric = metric
        self.batch_size = max(1, int(batch_size))
        self.client = connect(url, api_key, grpc_host, grpc_port)
        try:
            self._ensure_collection()
        except Exception:
            self.close()
            raise

    # ---- schema

    def _ensure_collection(self) -> None:
        try:
            if not self.client.collections.exists(self.collection_name):
                try:
                    self.client.collections.create(
                        self.collection_name,
                        description=_DESCRIPTION + (f" for collection '{self.made_for}'" if self.made_for else ""),
                        properties=list(_BASE_PROPERTIES),
                        vector_config=Configure.Vectors.self_provided(
                            vector_index_config=Configure.VectorIndex.hnsw(
                                distance_metric=_METRICS[self.metric]
                            )
                        ),
                        inverted_index_config=Configure.inverted_index(bm25_b=0.75, bm25_k1=1.2),
                    )
                except WeaviateBaseError:
                    if not self.client.collections.exists(self.collection_name):
                        raise  # not a race with another process creating it
            self.collection = self.client.collections.use(self.collection_name)
            self._load_properties()
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate collection {self.collection_name!r} setup failed: {e}") from e

    def _load_properties(self) -> None:
        config = self.collection.config.get()
        owner = _MADE_FOR.search(config.description or "")
        if self.made_for and owner and owner.group(1) != self.made_for:
            raise CollectionNameError(
                f"Weaviate stores {self.made_for!r} and {owner.group(1)!r} under the same name "
                f"({self.collection_name}), and it already holds {owner.group(1)!r}. "
                "Use that spelling, or pick another collection name."
            )
        self._properties: Dict[str, DataType] = {p.name: p.data_type for p in config.properties}
        # Text fields split into words (collections made by RAGFuse 1.0) can't match exact values.
        self._word_fields: Set[str] = {
            p.name
            for p in config.properties
            if p.name != "text" and p.data_type in _TEXT_TYPES and p.tokenization == Tokenization.WORD
        }

    def _warn_about_word_filters(self, fields: Set[str]) -> None:
        for field in sorted(fields & self._word_fields):
            _warn_once(
                f"words:{self.collection_name}:{field}",
                f"Weaviate: {self.collection_name}.{field} was created by RAGFuse 1.0 and stores words, "
                f"so filters on {field!r} match words rather than the exact value. To get exact matches, "
                "re-ingest into a new collection (RAGFUSE_VECTOR_STORE_COLLECTION).",
            )

    def _properties_for(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        props: Dict[str, Any] = {}
        for key, value in storable_metadata(metadata).items():
            if key not in self._properties:
                data_type = infer_data_type(value)
                # Text metadata matches as one whole value, so filters compare exact strings.
                tokenization = Tokenization.FIELD if data_type in _TEXT_TYPES else None
                try:
                    self.collection.config.add_property(
                        Property(name=key, data_type=data_type, tokenization=tokenization)
                    )
                except WeaviateBaseError:
                    pass  # another ingest may have added it; the reload below tells
                self._load_properties()
            existing = self._properties.get(key)
            if existing is None or not _fits(value, existing):
                _warn_once(
                    f"mismatch:{self.collection_name}:{key}",
                    f"Weaviate: metadata field {key!r} does not match the type already stored "
                    f"in {self.collection_name} ({existing}); skipped for those chunks.",
                )
                continue
            props[key] = value
        return props

    # ---- VectorStore interface

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        if len(documents) != len(embeddings):
            raise VectorStoreError("documents and embeddings lengths do not match")
        failures: List[str] = []
        try:
            objects = []
            for doc, vec in zip(documents, embeddings):
                props = self._properties_for(doc.metadata)
                props["text"] = doc.content
                objects.append(DataObject(properties=props, uuid=object_uuid(doc.doc_id), vector=vec))
            for start in range(0, len(objects), self.batch_size):
                result = self.collection.data.insert_many(objects[start:start + self.batch_size])
                failures.extend(err.message for err in result.errors.values())
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate insert failed: {e}") from e
        if failures:
            raise VectorStoreError(
                f"{len(failures)} of {len(documents)} chunks failed to store in Weaviate: {failures[0]}"
            )

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        if filters and "query_text" in filters:
            # RAGFuse 1.0 sent the hybrid question inside filters.
            filters = dict(filters)
            legacy = filters.pop("query_text")
            query_text = query_text or legacy
        where = normalize(filters)

        fields = filter_fields(where)
        try:
            if fields - set(self._properties):
                self._load_properties()  # another process may have added the field
            if where:
                pruned = prune_filter(where, self._properties)
                if pruned is False:
                    return []
                where = None if pruned is True else pruned
            self._warn_about_word_filters(fields)
            if query_text:
                res = self.collection.query.hybrid(
                    query=query_text,
                    query_properties=["text"],  # keywords come from the chunk, not file names
                    vector=query_embedding,
                    alpha=DEFAULT_ALPHA if alpha is None else float(alpha),
                    limit=int(k),
                    filters=to_weaviate_filter(where),
                    fusion_type=HybridFusion.RELATIVE_SCORE,
                    return_metadata=MetadataQuery(score=True),
                )
            else:
                res = self.collection.query.near_vector(
                    near_vector=query_embedding,
                    limit=int(k),
                    filters=to_weaviate_filter(where),
                    return_metadata=MetadataQuery(distance=True),
                )
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate query failed: {e}") from e

        out: List[Tuple[Document, float]] = []
        for obj in res.objects:
            meta = {key: read_value(value) for key, value in (obj.properties or {}).items() if value is not None}
            text = meta.pop("text", "")
            if query_text:
                score = float(obj.metadata.score or 0.0)
            else:
                score = score_from_distance(self.metric, float(obj.metadata.distance or 0.0))
            out.append((Document(content=text, metadata=meta, doc_id=str(obj.uuid), source=meta.get("source")), score))
        return out

    def delete_documents(self, document_ids: List[str]) -> None:
        if not document_ids:
            return
        try:
            for start in range(0, len(document_ids), _DELETE_BATCH):
                batch = [object_uuid(i) for i in document_ids[start:start + _DELETE_BATCH]]
                self.collection.data.delete_many(where=Filter.by_id().contains_any(batch))
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate delete failed: {e}") from e

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        keep = {object_uuid(i) for i in keep_ids}
        try:
            found = self.collection.query.fetch_objects(
                filters=Filter.by_property("source").equal(source),
                limit=_MAX_RESULTS,
                return_properties=["source"],
            ).objects
            if len(found) == _MAX_RESULTS:  # there may be more than one query can return
                found = self.collection.iterator(return_properties=["source"])
            # Compared again here: collections made by RAGFuse 1.0 match words, not the exact source.
            stale = [
                str(obj.uuid) for obj in found if obj.properties.get("source") == source and str(obj.uuid) not in keep
            ]
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate delete failed: {e}") from e
        self.delete_documents(stale)
        return len(stale)

    def purge_all(self) -> None:
        """Delete the whole collection, then recreate it empty so the store stays usable."""
        try:
            self.client.collections.delete(self.collection_name)
        except WeaviateBaseError as e:
            raise VectorStoreError(f"Weaviate purge failed: {e}") from e
        self._ensure_collection()

    def get_collection_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "collection": self.collection_name,
            "class": self.collection_name,  # the 1.0 key
            "metric": self.metric,
        }
        try:
            stats["count"] = self.collection.aggregate.over_all(total_count=True).total_count
        except WeaviateBaseError:
            stats["count"] = None
        return stats

    def close(self) -> None:
        client, self.client = getattr(self, "client", None), None
        if client is not None:
            try:
                client.close()
            except Exception:  # closing must never raise
                pass

    def __del__(self) -> None:  # last resort for callers that never close
        self.close()
