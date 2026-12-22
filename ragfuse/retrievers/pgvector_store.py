# ragfuse/retrievers/pgvector_store.py
"""
PostgreSQL vector store, on the pgvector extension and psycopg 3.

Each RAGFuse collection is one table, ``ragfuse_<collection>``, created on first
use: the chunk text, its metadata as JSONB, its vector (HNSW index, cosine) and
a full-text column for hybrid search.

Filters use RAGFuse's shared filter language (ragfuse.filters). Field names and
values are always bound as parameters, never written into the SQL.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import uuid
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

import psycopg
from psycopg import sql

from ..filters import RANGES, normalize
from ..interfaces import VectorStore
from ..models import Document, VectorStoreError

logger = logging.getLogger(__name__)

TABLE_PREFIX = "ragfuse_"
MAX_NAME_BYTES = 63  # PostgreSQL cuts longer names without an error
MIN_PGVECTOR = (0, 8)  # iterative index scans, which filtered searches need
MAX_INDEXED_DIMENSION = 2000  # HNSW limit for the `vector` type
MIN_EF_SEARCH, MAX_EF_SEARCH = 100, 1000
DEFAULT_ALPHA = 0.5
_RANGE_SIGNS = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
# Any word of the question may match: plainto_tsquery alone would require all of them.
_WORDS = sql.SQL("replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery")


# ---------------------------------------------------------------- helpers

def table_name(collection: str) -> str:
    """``ragfuse_<collection>``; names too long for PostgreSQL end in a hash instead of being cut."""
    name = TABLE_PREFIX + collection
    if len(name.encode()) <= MAX_NAME_BYTES:
        return name
    digest = hashlib.sha256(collection.encode()).hexdigest()[:12]
    return name.encode()[: MAX_NAME_BYTES - 13].decode("utf-8", "ignore") + "_" + digest


def clean(value: Any) -> Any:
    """The value without what PostgreSQL can't store: NUL characters and lone surrogates."""
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def _storable(key: str, value: Any) -> bool:
    if value is None:
        return False
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (TypeError, ValueError):
        logger.warning("PostgreSQL: metadata field %r skipped; its value is not JSON (%s).", key, type(value).__name__)
        return False


def _equals(field: str, value: Any) -> Tuple[sql.Composable, List[Any]]:
    # The second form matches a list that holds the value. Both use the GIN index.
    field, value = clean(field), clean(value)
    return (
        sql.SQL("(metadata @> %s::jsonb OR metadata @> %s::jsonb)"),
        [json.dumps({field: value}), json.dumps({field: [value]})],
    )


def _join(op: str, parts: Sequence[Tuple[sql.Composable, List[Any]]]) -> Tuple[sql.Composable, List[Any]]:
    clause = sql.SQL("({})").format(sql.SQL(f" {op} ").join([c for c, _ in parts]))
    return clause, [p for _, params in parts for p in params]


def _condition(f: Dict[str, Any]) -> Tuple[sql.Composable, List[Any]]:
    ((key, value),) = f.items()
    if key in ("$and", "$or"):
        return _join(key[1:].upper(), [_condition(part) for part in value])
    ((op, operand),) = value.items()
    if op in RANGES:
        path = f"$[*] ? (@ {_RANGE_SIGNS[op]} $v)"
        return (
            sql.SQL("coalesce(jsonb_path_exists(metadata -> %s::text, {}, %s::jsonb), false)").format(sql.Literal(path)),
            [clean(key), json.dumps({"v": operand})],
        )
    values = operand if op in ("$in", "$nin") else [operand]
    clause, params = _join("OR", [_equals(key, v) for v in values])
    if op in ("$ne", "$nin"):
        clause = sql.SQL("NOT {}").format(clause)
    return clause, params


def to_pg_filter(filters: Optional[Dict[str, Any]]) -> Tuple[Optional[sql.Composable], List[Any]]:
    """Translate a RAGFuse filter into a WHERE condition and its parameters (None for no filter)."""
    f = normalize(filters)
    return (None, []) if f is None else _condition(f)


def blend(rows: Sequence[Tuple[float, float]], alpha: float) -> List[float]:
    """
    Hybrid scores for (similarity, keyword rank) pairs, on the same dial as Weaviate:
    each side is scaled to 0..1, then weighed with alpha (0 = keywords, 1 = meaning).
    """
    if not rows:
        return []
    low, high = min(s for s, _ in rows), max(s for s, _ in rows)
    top_rank = max(r for _, r in rows) or 1.0
    return [
        alpha * ((s - low) / (high - low) if high > low else 1.0) + (1 - alpha) * (r / top_rank)
        for s, r in rows
    ]


def _similarity(distance: Optional[float]) -> float:
    """Cosine similarity; an all-zero vector has no direction, so it scores 0."""
    return 0.0 if distance is None or math.isnan(distance) else 1.0 - float(distance)


# ---------------------------------------------------------------- store

class PgVectorStore(VectorStore):
    """PostgreSQL with pgvector, with hybrid search (see VectorStore.similarity_search)."""

    supports_hybrid = True

    def __init__(self, *, url: str, collection_name: str = "default", dimension: int) -> None:
        self.collection_name = collection_name
        self.dimension = int(dimension)
        self.table = table_name(clean(collection_name))
        self._url = url
        self.conn: Optional[psycopg.Connection] = self._connect()
        try:
            self._run("setup", self._ensure_table)
        except BaseException:
            self.close()
            raise

    # ---- connection

    def _connect(self) -> psycopg.Connection:
        try:
            options = psycopg.conninfo.conninfo_to_dict(self._url)
        except psycopg.Error:
            # The parser's own message repeats the URL, password included.
            raise VectorStoreError(
                "The PostgreSQL URL could not be read. It should look like "
                "postgresql://user:password@host:5432/database (RAGFUSE_VECTOR_STORE_PGVECTOR_URL)."
            ) from None
        options.setdefault("connect_timeout", 10)
        try:
            # prepare_threshold=None: prepared statements break behind PgBouncer-style poolers.
            return psycopg.connect(**options, autocommit=True, prepare_threshold=None)
        except psycopg.Error as e:
            raise VectorStoreError(f"Could not connect to PostgreSQL: {e}") from e

    def _run(self, action: str, work: Callable[[psycopg.Connection], Any]) -> Any:
        """Run `work` in a transaction. If the server dropped the connection, reconnect and try once more."""
        for attempt in (1, 2):
            if self.conn is None or self.conn.closed:
                self.conn = self._connect()
            try:
                with self.conn.transaction():
                    return work(self.conn)
            except psycopg.Error as e:
                if attempt == 1 and isinstance(e, psycopg.OperationalError) and self.conn.closed:
                    continue
                raise VectorStoreError(f"PostgreSQL {action} failed: {e}") from e

    # ---- schema

    def _extension(self, conn: psycopg.Connection) -> Optional[Tuple[str, str]]:
        return conn.execute(
            "SELECT e.extversion, n.nspname FROM pg_extension e "
            "JOIN pg_namespace n ON n.oid = e.extnamespace WHERE e.extname = 'vector'"
        ).fetchone()

    def _stored_dimension(self, conn: psycopg.Connection) -> Optional[int]:
        row = conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = to_regclass(%s) AND attname = 'embedding' AND NOT attisdropped",
            [sql.Identifier(self.table).as_string(conn)],
        ).fetchone()
        return row[0] if row else None

    def _ensure_table(self, conn: psycopg.Connection) -> None:
        extension, stored = self._extension(conn), self._stored_dimension(conn)
        if extension is None or stored is None:
            # One process creates; the others wait here and then find it done.
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('ragfuse'))")
            extension, stored = self._extension(conn), self._stored_dimension(conn)
        if extension is None:
            try:
                with conn.transaction():
                    conn.execute("CREATE EXTENSION vector")
            except psycopg.Error as e:
                raise VectorStoreError(
                    "This PostgreSQL database doesn't have pgvector turned on, and RAGFuse could not turn it on: "
                    f"{e}. Install pgvector on the server, then run CREATE EXTENSION vector as a database owner."
                ) from e
            extension = self._extension(conn)
        version, schema = extension
        if tuple(int(p) for p in version.split(".")[:2]) < MIN_PGVECTOR:
            raise VectorStoreError(
                f"RAGFuse needs pgvector 0.8 or newer; this database has {version}. "
                "Upgrade it on the server, then run ALTER EXTENSION vector UPDATE."
            )
        self._type = sql.SQL("{}.vector").format(sql.Identifier(schema))
        self._distance = sql.SQL("embedding OPERATOR({}.<=>) %s::{}").format(sql.Identifier(schema), self._type)
        if stored is None:
            self._create_table(conn, schema)
        elif stored != self.dimension:
            raise VectorStoreError(
                f"The embedding model makes {self.dimension}-dimension vectors, but PostgreSQL table "
                f"{self.table!r} holds {stored}-dimension ones. Use another collection "
                "(RAGFUSE_VECTOR_STORE_COLLECTION) or the embedding model it was built with."
            )

    def _create_table(self, conn: psycopg.Connection, schema: str) -> None:
        table = sql.Identifier(self.table)
        conn.execute(
            sql.SQL(
                "CREATE TABLE {} (id text PRIMARY KEY, content text NOT NULL, metadata jsonb NOT NULL, "
                "embedding {}({}) NOT NULL, "
                "search tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED)"
            ).format(table, self._type, sql.Literal(self.dimension))
        )
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gin (metadata jsonb_path_ops)").format(table))
        conn.execute(sql.SQL("CREATE INDEX ON {} USING gin (search)").format(table))
        if self.dimension <= MAX_INDEXED_DIMENSION:
            conn.execute(
                sql.SQL("CREATE INDEX ON {} USING hnsw (embedding {}.vector_cosine_ops)").format(
                    table, sql.Identifier(schema)
                )
            )
        else:
            logger.warning(
                "PostgreSQL: pgvector indexes vectors of up to %d dimensions and this model makes %d, "
                "so searches in %s compare every chunk. That is exact, but slow for large collections.",
                MAX_INDEXED_DIMENSION, self.dimension, self.table,
            )

    # ---- search

    def _vector(self, values: Sequence[float]) -> str:
        if len(values) != self.dimension:
            raise VectorStoreError(
                f"An embedding has {len(values)} dimensions; collection {self.collection_name!r} needs {self.dimension}."
            )
        return "[" + ",".join(repr(float(x)) for x in values) + "]"

    def _search_sql(
        self,
        embedding: Sequence[float],
        limit: int,
        filters: Optional[Dict[str, Any]],
        words: Optional[str],
        *,
        by_rank: bool,
        exact: bool = False,
    ) -> Tuple[sql.Composable, List[Any]]:
        """
        Rows of (id, content, metadata, distance, keyword rank), nearest first or best keyword match first.
        `exact` compares every matching row: the vector index can't sort by "distance + 0".
        """
        vector = self._vector(embedding)
        rank, rank_params = (sql.SQL("0"), []) if words is None else (
            sql.SQL("ts_rank(search, {})").format(_WORDS), [words]
        )
        params: List[Any] = [vector, *rank_params]
        where, where_params = to_pg_filter(filters)
        conditions = [] if where is None else [where]
        params += where_params
        if by_rank:
            conditions.append(sql.SQL("search @@ {}").format(_WORDS))
            params.append(words)
            order = sql.SQL("{} DESC, id").format(rank)
            params += rank_params
        else:
            order = sql.SQL("({}) + 0").format(self._distance) if exact else self._distance
            params.append(vector)
        query = sql.SQL("SELECT id, content, metadata, {}, {} FROM {}{} ORDER BY {} LIMIT %s").format(
            self._distance,
            rank,
            sql.Identifier(self.table),
            sql.SQL(" WHERE {}").format(sql.SQL(" AND ").join(conditions)) if conditions else sql.SQL(""),
            order,
        )
        return query, [*params, limit]

    def _nearest(self, conn, embedding, limit, filters, words=None) -> List[Tuple]:
        query, params = self._search_sql(embedding, limit, filters, words, by_rank=False)
        # A wider search than pgvector's default of 40 misses fewer of the nearest chunks, and
        # the iterative scan keeps going when the filter drops most of what was found.
        conn.execute(
            "SELECT set_config('hnsw.ef_search', %s, true), set_config('hnsw.iterative_scan', 'strict_order', true)",
            [str(min(MAX_EF_SEARCH, max(MIN_EF_SEARCH, 2 * limit)))],
        )
        rows = conn.execute(query, params).fetchall()
        if filters and len(rows) < limit:
            # The index stops after hnsw.max_scan_tuples rows, so compare every match when it fell short.
            query, params = self._search_sql(embedding, limit, filters, words, by_rank=False, exact=True)
            rows = conn.execute(query, params).fetchall()
        return rows

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        *,
        query_text: Optional[str] = None,
        alpha: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        k = int(k)
        where = normalize(filters)
        balance = DEFAULT_ALPHA if alpha is None else float(alpha)
        if not query_text or balance >= 1:
            rows = self._run("search", lambda conn: self._nearest(conn, query_embedding, k, where))
            scores = [_similarity(row[3]) for row in rows]
        else:
            words = clean(query_text)
            pool = min(MAX_EF_SEARCH, max(100, 4 * k))

            def candidates(conn: psycopg.Connection) -> List[Tuple]:
                found = {}
                if balance > 0:
                    found = {row[0]: row for row in self._nearest(conn, query_embedding, pool, where, words)}
                query, params = self._search_sql(query_embedding, pool, where, words, by_rank=True)
                found.update({row[0]: row for row in conn.execute(query, params).fetchall()})
                return list(found.values())

            rows = self._run("search", candidates)
            scores = blend([(_similarity(row[3]), float(row[4])) for row in rows], balance)
            order = sorted(range(len(rows)), key=lambda i: -scores[i])[:k]
            rows, scores = [rows[i] for i in order], [scores[i] for i in order]
        return [
            (
                Document(
                    content=content,
                    metadata=metadata,
                    doc_id=doc_id,
                    source=metadata.get("source"),
                    chunk_index=metadata.get("chunk_index"),
                ),
                score,
            )
            for (doc_id, content, metadata, _, _), score in zip(rows, scores)
        ]

    # ---- writing

    def add_documents(self, documents: List[Document], embeddings: List[List[float]]) -> None:
        if len(documents) != len(embeddings):
            raise VectorStoreError(f"{len(documents)} documents but {len(embeddings)} embeddings.")
        rows = []
        for doc, vector in zip(documents, embeddings):
            metadata = {k: v for k, v in (doc.metadata or {}).items() if _storable(k, v)}
            if doc.source is not None:
                metadata["source"] = doc.source
            if doc.chunk_index is not None:
                metadata["chunk_index"] = int(doc.chunk_index)
            rows.append(
                (doc.doc_id or str(uuid.uuid4()), clean(doc.content), json.dumps(clean(metadata)), self._vector(vector))
            )
        insert = sql.SQL(
            "INSERT INTO {} (id, content, metadata, embedding) VALUES (%s, %s, %s::jsonb, %s::{}) "
            "ON CONFLICT (id) DO UPDATE SET content = excluded.content, metadata = excluded.metadata, "
            "embedding = excluded.embedding"
        ).format(sql.Identifier(self.table), self._type)

        def write(conn: psycopg.Connection) -> None:
            with conn.cursor() as cursor:
                cursor.executemany(insert, rows)

        self._run("insert", write)

    def delete_documents(self, document_ids: List[str]) -> None:
        if not document_ids:
            return
        query = sql.SQL("DELETE FROM {} WHERE id = ANY(%s)").format(sql.Identifier(self.table))
        self._run("delete", lambda conn: conn.execute(query, [list(document_ids)]))

    def delete_source(self, source: str, keep_ids: Collection[str] = ()) -> int:
        query = sql.SQL("DELETE FROM {} WHERE metadata @> %s::jsonb AND NOT (id = ANY(%s))").format(
            sql.Identifier(self.table)
        )
        params = [json.dumps({"source": clean(source)}), list(keep_ids)]
        return self._run("delete", lambda conn: conn.execute(query, params).rowcount)

    def purge_all(self) -> None:
        """Delete every chunk in the collection; the empty table stays."""
        query = sql.SQL("TRUNCATE {}").format(sql.Identifier(self.table))
        self._run("purge", lambda conn: conn.execute(query))

    # ---- the rest

    def get_collection_stats(self) -> Dict[str, Any]:
        query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(self.table))
        return {
            "collection": self.collection_name,
            "table": self.table,
            "count": self._run("count", lambda conn: conn.execute(query).fetchone()[0]),
            "dimension": self.dimension,
        }

    def close(self) -> None:
        conn, self.conn = getattr(self, "conn", None), None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # closing must never raise
                pass

    def __del__(self) -> None:
        self.close()
