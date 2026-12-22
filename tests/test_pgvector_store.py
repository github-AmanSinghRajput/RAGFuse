# tests/test_pgvector_store.py
"""
PgVectorStore: SQL building and score blending need no database.

The rest runs against a real PostgreSQL with pgvector, and is skipped unless
RAGFUSE_TEST_PGVECTOR_URL is set, for example:

    docker run -d -e POSTGRES_PASSWORD=ragfuse -p 5432:5432 pgvector/pgvector:1.0.0-pg18
    RAGFUSE_TEST_PGVECTOR_URL=postgresql://postgres:ragfuse@localhost:5432/postgres pytest tests/test_pgvector_store.py
"""
import logging
import math
import os
import random
import uuid

import pytest

psycopg = pytest.importorskip("psycopg")

from ragfuse.config import RAGConfig
from ragfuse.models import ConfigurationError, Document, VectorStoreError
from ragfuse.providers.registry import create_vector_store
from ragfuse.retrievers import pgvector_store as pg

URL = os.getenv("RAGFUSE_TEST_PGVECTOR_URL")
needs_postgres = pytest.mark.skipif(not URL, reason="set RAGFUSE_TEST_PGVECTOR_URL to run")


# ---- no database needed -------------------------------------------------------

def test_every_collection_gets_its_own_table_name():
    long_a, long_b = "a" * 60 + "-one", "a" * 60 + "-two"
    names = {pg.table_name(c) for c in ["team-a", "team_a", "Team-a", long_a, long_b]}

    assert pg.table_name("team-a") == "ragfuse_team-a"
    assert len(names) == 5
    # PostgreSQL silently cuts longer names, which would merge two collections.
    assert all(len(n.encode()) <= 63 for n in names)


def _sql(filters):
    clause, params = pg.to_pg_filter(filters)
    return (clause.as_string(None), params) if clause is not None else (None, params)


def test_no_filter_adds_no_condition():
    assert _sql(None) == (None, [])
    assert _sql({}) == (None, [])


def test_filter_values_and_field_names_are_bound_never_written_into_the_sql():
    nasty = "x'); DROP TABLE users; --"

    text, params = _sql({"$or": [{nasty: nasty}, {nasty: {"$gt": 3}}, {nasty: {"$nin": [nasty]}}]})

    assert "DROP TABLE" not in text
    assert any(nasty in str(p) for p in params)
    assert text.count("%s") == len(params)


def test_blend_weighs_meaning_against_keywords():
    # (similarity, keyword rank)
    near, keyword, both = (0.9, 0.0), (0.1, 0.5), (0.5, 0.25)

    assert pg.blend([near, keyword, both], 1.0) == pytest.approx([1.0, 0.0, 0.5])
    assert pg.blend([near, keyword, both], 0.0) == pytest.approx([0.0, 1.0, 0.5])
    assert pg.blend([near, keyword, both], 0.5) == pytest.approx([0.5, 0.5, 0.5])


def test_blend_copes_with_equal_similarities_and_no_keyword_match():
    assert pg.blend([(0.4, 0.0), (0.4, 0.0)], 0.5) == pytest.approx([0.5, 0.5])
    assert pg.blend([], 0.5) == []


def test_text_postgres_cannot_store_is_cleaned():
    # PDF text layers often hold NUL characters and lone surrogates.
    assert pg.clean("a\x00b\ud800c") == "ab?c"
    assert pg.clean({"k\x00": ["x\x00", {"y": "z\x00"}], "n": 1}) == {"k": ["x", {"y": "z"}], "n": 1}


class _Embeddings:
    def __init__(self, dimension=3):
        self.dimension = dimension

    def get_dimension(self):
        return self.dimension


def test_registry_without_a_url_names_the_setting():
    with pytest.raises(ConfigurationError, match="RAGFUSE_VECTOR_STORE_PGVECTOR_URL"):
        create_vector_store(RAGConfig(vector_store={"provider": "pgvector"}), _Embeddings())


def test_the_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_PROVIDER", "pgvector")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_PGVECTOR_URL", "postgresql://u:p@db/rag")

    assert RAGConfig.from_sources().vector_store.pgvector_url == "postgresql://u:p@db/rag"


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://ann:s3cret-pw@127.0.0.1:1/rag",           # nothing listens there
        "postgresql+psycopg2://ann:s3cret-pw@127.0.0.1:1/rag",  # SQLAlchemy spelling, which libpq can't read
    ],
)
def test_a_failed_connection_is_a_clear_error_without_the_password(url):
    with pytest.raises(VectorStoreError, match="PostgreSQL") as err:
        pg.PgVectorStore(url=url, collection_name="c", dimension=3)

    chain, error = "", err.value
    while error is not None:
        chain, error = chain + str(error), None if error.__suppress_context__ else error.__context__
    assert "s3cret-pw" not in chain


# ---- against a real server ------------------------------------------------------

@pytest.fixture
def make_store():
    stores = []

    def make(collection=None, dimension=3):
        store = pg.PgVectorStore(url=URL, collection_name=collection or f"t_{uuid.uuid4().hex[:12]}", dimension=dimension)
        stores.append(store)
        return store

    yield make
    with psycopg.connect(URL, autocommit=True) as conn:
        for store in stores:
            store.close()
            conn.execute(psycopg.sql.SQL("DROP TABLE IF EXISTS {}").format(psycopg.sql.Identifier(store.table)))


def _doc(text, doc_id=None, **meta):
    return Document(text, dict(meta), doc_id=doc_id or str(uuid.uuid4()), source=meta.get("source"),
                    chunk_index=meta.get("chunk_index"))


FRUIT = [
    (_doc("apples are red", source="a.txt", chunk_index=0, author="Ann", year=2020, score=1.5, draft=True), [1.0, 0.0, 0.0]),
    (_doc("bananas are yellow", source="b.txt", chunk_index=1, author="Ben", year=2021, score=2.5, draft=False), [0.0, 1.0, 0.0]),
    (_doc("cherries are small", source="a.txt", chunk_index=2, author="Cat", year=2022, score=3.5, draft=False), [0.0, 0.0, 1.0]),
]


@pytest.fixture
def fruit(make_store):
    store = make_store()
    store.add_documents([d for d, _ in FRUIT], [v for _, v in FRUIT])
    return store


def _texts(results):
    return {doc.content.split()[0] for doc, _ in results}


@needs_postgres
def test_nearest_chunk_comes_first_with_a_cosine_score(fruit):
    results = fruit.similarity_search([1.0, 0.1, 0.0], k=2)

    assert [d.content for d, _ in results] == ["apples are red", "bananas are yellow"]
    assert results[0][1] == pytest.approx(0.995, abs=0.001)


@needs_postgres
def test_text_ids_and_metadata_round_trip(fruit):
    doc, _ = fruit.similarity_search([1.0, 0.0, 0.0], k=1)[0]

    assert doc.doc_id == FRUIT[0][0].doc_id
    assert (doc.source, doc.chunk_index) == ("a.txt", 0)
    assert doc.metadata == FRUIT[0][0].metadata


@needs_postgres
@pytest.mark.parametrize("alpha, first", [(0.0, "zyxquartz"), (1.0, "abc")])
def test_alpha_moves_between_keywords_and_meaning(make_store, alpha, first):
    store = make_store()
    store.add_documents(
        [_doc("zyxquartz lives here", source="rare.txt"), _doc("abc abc abc", source="near.txt")],
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    )

    results = store.similarity_search([1.0, 0.0, 0.0], k=2, query_text="where is zyxquartz?", alpha=alpha)

    assert results[0][0].content.split()[0] == first


@needs_postgres
def test_a_natural_question_matches_on_some_of_its_words(fruit):
    # Every word is optional: no chunk holds all of "colour", "cherry" and "today".
    results = fruit.similarity_search([1.0, 0.0, 0.0], k=3, query_text="What colour is a cherry today?", alpha=0.0)

    assert [d.content for d, _ in results] == ["cherries are small"]


@needs_postgres
@pytest.mark.parametrize("question", ["the and of", "", "!!! ??? '\" \\ & | ( ) <-> :*", "a&b | c 'd'"])
def test_questions_with_only_stop_words_or_symbols_are_safe(fruit, question):
    results = fruit.similarity_search([1.0, 0.0, 0.0], k=2, query_text=question, alpha=0.5)

    assert results[0][0].content == "apples are red"  # meaning still decides


@needs_postgres
def test_hybrid_respects_filters(fruit):
    results = fruit.similarity_search(
        [1.0, 0.0, 0.0], k=5, filters={"source": "b.txt"}, query_text="apples bananas", alpha=0.5
    )

    assert _texts(results) == {"bananas"}


@needs_postgres
def test_a_rare_filter_finds_every_match_when_the_index_gives_up(make_store):
    store = make_store()
    docs = [_doc(f"chunk {i}", source="rare.txt" if i >= 396 else "common.txt") for i in range(400)]
    store.add_documents(docs, [[1.0, i / 400, 0.0] for i in range(400)])
    store.conn.execute("SET enable_seqscan = off")  # small tables skip the vector index otherwise
    store.conn.execute("SET enable_bitmapscan = off")
    store.conn.execute("SET hnsw.max_scan_tuples = 1")  # as in a table much bigger than the limit

    # The four matches are the farthest of 400, far beyond where the index stops.
    assert len(store.similarity_search([1.0, 0.0, 0.0], k=10, filters={"source": "rare.txt"})) == 4


@needs_postgres
def test_the_search_is_wide_enough_to_find_the_nearest_chunks(make_store):
    # On these vectors pgvector's default width misses some of the true top 10.
    rng = random.Random(1)
    vectors = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(3000)]
    store = make_store(dimension=64)
    store.add_documents([_doc(str(i), doc_id=str(i)) for i in range(len(vectors))], vectors)
    store.conn.execute("SET enable_seqscan = off")

    found = 0
    for _ in range(20):
        query = [rng.gauss(0, 1) for _ in range(64)]
        by_cosine = sorted(range(len(vectors)), key=lambda i: -sum(a * b for a, b in zip(query, vectors[i])) / math.hypot(*vectors[i]))
        found += len({str(i) for i in by_cosine[:10]} & {d.doc_id for d, _ in store.similarity_search(query, k=10)})

    assert found >= 196  # of 200


@needs_postgres
def test_the_index_is_used(make_store):
    store = make_store()
    store.add_documents([_doc(f"c {i}") for i in range(50)], [[1.0, i / 50, 0.0] for i in range(50)])
    store.conn.execute("SET enable_seqscan = off")
    query, params = store._search_sql([1.0, 0.0, 0.0], 5, None, None, by_rank=False)

    plan = "\n".join(r[0] for r in store.conn.execute(psycopg.sql.SQL("EXPLAIN ") + query, params).fetchall())

    assert "embedding" in plan and "Index Scan" in plan


@needs_postgres
def test_same_id_twice_overwrites(make_store):
    store = make_store()
    store.add_documents([_doc("v1", doc_id="same")], [[1.0, 0.0, 0.0]])
    store.add_documents([_doc("v2", doc_id="same")], [[1.0, 0.0, 0.0]])

    assert [d.content for d, _ in store.similarity_search([1.0, 0.0, 0.0], k=5)] == ["v2"]


@needs_postgres
def test_delete_source_keeps_other_files_and_the_ids_it_is_told_to(fruit):
    removed = fruit.delete_source("a.txt", keep_ids={FRUIT[0][0].doc_id})

    assert removed == 1
    assert _texts(fruit.similarity_search([1.0, 1.0, 1.0], k=5)) == {"apples", "bananas"}


@needs_postgres
def test_delete_purge_and_stats(fruit):
    fruit.delete_documents([FRUIT[1][0].doc_id, "never-stored"])
    fruit.delete_documents([])
    stats = fruit.get_collection_stats()
    assert (stats["count"], stats["dimension"], stats["collection"]) == (2, 3, fruit.collection_name)

    fruit.purge_all()

    assert fruit.get_collection_stats()["count"] == 0
    fruit.add_documents([FRUIT[0][0]], [FRUIT[0][1]])
    assert fruit.get_collection_stats()["count"] == 1


@needs_postgres
def test_metadata_postgres_cannot_hold_is_skipped_with_a_warning(make_store, caplog):
    store = make_store()

    with caplog.at_level(logging.WARNING, logger="ragfuse.retrievers.pgvector_store"):
        store.add_documents(
            [_doc("x\x00y", source="a.txt", missing=None, tags=["a", "b"], bad=object(), nan=float("nan"))],
            [[1.0, 0.0, 0.0]],
        )

    doc, _ = store.similarity_search([1.0, 0.0, 0.0], k=1)[0]
    assert doc.content == "xy"
    assert doc.metadata == {"source": "a.txt", "tags": ["a", "b"]}
    assert "'bad'" in caplog.text and "'nan'" in caplog.text


@needs_postgres
def test_mismatched_lengths_and_dimensions_are_errors(make_store):
    store = make_store()

    with pytest.raises(VectorStoreError, match="2 documents but 1 embeddings"):
        store.add_documents([_doc("a"), _doc("b")], [[1.0, 0.0, 0.0]])
    with pytest.raises(VectorStoreError, match="2 dimensions.*needs 3"):
        store.add_documents([_doc("a")], [[1.0, 0.0]])


@needs_postgres
def test_reopening_keeps_the_data_and_checks_the_dimension(make_store):
    first = make_store()
    first.add_documents([FRUIT[0][0]], [FRUIT[0][1]])
    first.close()
    first.close()  # twice is fine

    assert make_store(first.collection_name).get_collection_stats()["count"] == 1
    with pytest.raises(VectorStoreError, match="768.*3"):
        make_store(first.collection_name, dimension=768)


@needs_postgres
def test_dash_and_underscore_names_are_separate_collections(make_store):
    tail = uuid.uuid4().hex[:8]
    dash, underscore = make_store(f"team-{tail}"), make_store(f"team_{tail}")
    dash.add_documents([_doc("only here")], [[1.0, 0.0, 0.0]])

    assert underscore.get_collection_stats()["count"] == 0


@needs_postgres
def test_vectors_too_long_for_an_index_still_work(make_store, caplog):
    with caplog.at_level(logging.WARNING, logger="ragfuse.retrievers.pgvector_store"):
        store = make_store(dimension=2500)
    store.add_documents([_doc("long")], [[1.0] + [0.0] * 2499])

    assert store.similarity_search([1.0] + [0.0] * 2499, k=1)[0][1] == pytest.approx(1.0)
    assert "2000" in caplog.text


@needs_postgres
def test_a_dropped_connection_is_reopened(fruit):
    # Hosted Postgres closes idle connections, for example while a big PDF is being embedded.
    pid = fruit.conn.info.backend_pid
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute("SELECT pg_terminate_backend(%s)", [pid])

    assert _texts(fruit.similarity_search([1.0, 0.0, 0.0], k=1)) == {"apples"}


@needs_postgres
def test_two_processes_can_create_the_same_collection_at_once(make_store):
    from concurrent.futures import ThreadPoolExecutor

    name = f"t_{uuid.uuid4().hex[:12]}"
    with ThreadPoolExecutor(4) as pool:
        stores = list(pool.map(lambda _: make_store(name), range(4)))

    assert {s.table for s in stores} == {f"ragfuse_{name}"}


@needs_postgres
def test_the_extension_may_live_in_another_schema(make_store):
    # Supabase installs extensions outside the default search path.
    database = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as admin:
        admin.execute(psycopg.sql.SQL("CREATE DATABASE {}").format(psycopg.sql.Identifier(database)))
    url = psycopg.conninfo.make_conninfo(URL, dbname=database)
    try:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("CREATE SCHEMA extensions")
            conn.execute("CREATE EXTENSION vector SCHEMA extensions")
        store = pg.PgVectorStore(url=url, collection_name="c", dimension=3)
        try:
            store.add_documents([d for d, _ in FRUIT], [v for _, v in FRUIT])
            assert _texts(store.similarity_search([1.0, 0.0, 0.0], k=1, query_text="apples")) == {"apples"}
        finally:
            store.close()
    finally:
        with psycopg.connect(URL, autocommit=True) as admin:
            admin.execute(psycopg.sql.SQL("DROP DATABASE {} WITH (FORCE)").format(psycopg.sql.Identifier(database)))


@needs_postgres
def test_registry_opens_the_configured_database():
    cfg = RAGConfig(vector_store={"provider": "pgvector", "pgvector_url": URL, "collection": f"t_{uuid.uuid4().hex[:8]}"})

    store = create_vector_store(cfg, _Embeddings())
    try:
        assert (store.collection_name, store.dimension, store.supports_hybrid) == (cfg.vector_store.collection, 3, True)
    finally:
        store.conn.execute(psycopg.sql.SQL("DROP TABLE {}").format(psycopg.sql.Identifier(store.table)))
        store.close()
