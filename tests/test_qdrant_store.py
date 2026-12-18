# tests/test_qdrant_store.py
"""
QdrantStore against real qdrant-client code.

Every test runs in embedded mode (a folder in tmp_path, no server). Set
RAGFUSE_TEST_QDRANT_URL (e.g. http://localhost:6333) to run them against a
Qdrant server as well.
"""
import os
import uuid

import pytest

pytest.importorskip("qdrant_client")

from ragfuse.config import RAGConfig
from ragfuse.models import Document, VectorStoreError
from ragfuse.retrievers import qdrant_store
from ragfuse.retrievers.qdrant_store import QdrantStore, point_id

SERVER_URL = os.getenv("RAGFUSE_TEST_QDRANT_URL")
MODES = ["local"] + (["server"] if SERVER_URL else [])


@pytest.fixture(params=MODES)
def make_store(request, tmp_path):
    opened, names = [], set()
    suffix = uuid.uuid4().hex[:10]  # server runs share one Qdrant: keep every name unique

    def make(collection=None, dimension=3, path=None):
        name = f"{collection or 't'}_{suffix}" if request.param == "server" else (collection or f"t_{uuid.uuid4().hex[:10]}")
        names.add(name)
        if request.param == "server":
            store = QdrantStore(collection_name=name, dimension=dimension, url=SERVER_URL)
        else:
            store = QdrantStore(collection_name=name, dimension=dimension, path=str(path or tmp_path / "qdrant"))
        opened.append(store)
        return store

    yield make
    for store in opened:
        store.close()
    if request.param == "server":
        from qdrant_client import QdrantClient

        cleanup = QdrantClient(url=SERVER_URL)
        for name in names:
            cleanup.delete_collection(name)
        cleanup.close()


def _doc(text, doc_id=None, **meta):
    return Document(text, dict(meta), doc_id=doc_id or str(uuid.uuid4()), source=meta.get("source"),
                    chunk_index=meta.get("chunk_index"))


FRUIT = [
    (_doc("apples", source="a.txt", chunk_index=0, author="Ann", year=2020, score=1.5, draft=True), [1.0, 0.0, 0.0]),
    (_doc("bananas", source="b.txt", chunk_index=1, author="Ben", year=2021, score=2.5, draft=False), [0.0, 1.0, 0.0]),
    (_doc("cherries", source="a.txt", chunk_index=2, author="Cat", year=2022, score=3.5, draft=False), [0.0, 0.0, 1.0]),
]


def _fruit_store(make_store):
    store = make_store()
    store.add_documents([d for d, _ in FRUIT], [v for _, v in FRUIT])
    return store


def _texts(results):
    return {doc.content for doc, _ in results}


def test_nearest_chunk_comes_first_with_a_cosine_score(make_store):
    store = _fruit_store(make_store)

    results = store.similarity_search([1.0, 0.1, 0.0], k=2)

    assert [d.content for d, _ in results] == ["apples", "bananas"]
    assert results[0][1] == pytest.approx(0.995, abs=0.001)
    assert results[0][1] > results[1][1]


def test_text_ids_and_metadata_round_trip(make_store):
    store = _fruit_store(make_store)

    doc, _ = store.similarity_search([1.0, 0.0, 0.0], k=1)[0]

    assert doc.doc_id == FRUIT[0][0].doc_id
    assert (doc.source, doc.chunk_index) == ("a.txt", 0)
    assert doc.metadata == {"source": "a.txt", "chunk_index": 0, "author": "Ann", "year": 2020, "score": 1.5, "draft": True}


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"source": "a.txt"}, {"apples", "cherries"}),
        ({"source": {"$ne": "a.txt"}}, {"bananas"}),
        ({"chunk_index": {"$gt": 0}}, {"bananas", "cherries"}),
        ({"chunk_index": {"$gte": 1}}, {"bananas", "cherries"}),
        ({"year": {"$lt": 2021}}, {"apples"}),
        ({"year": {"$lte": 2021}}, {"apples", "bananas"}),
        ({"score": {"$gt": 2}}, {"bananas", "cherries"}),
        ({"score": 2.5}, {"bananas"}),
        ({"draft": True}, {"apples"}),
        ({"author": {"$in": ["Ann", "Cat"]}}, {"apples", "cherries"}),
        ({"year": {"$in": [2020, 2022]}}, {"apples", "cherries"}),
        ({"draft": {"$in": [True]}}, {"apples"}),
        ({"score": {"$in": [1.5, 3.5]}}, {"apples", "cherries"}),
        ({"author": {"$nin": ["Ann"]}}, {"bananas", "cherries"}),
        ({"source": "a.txt", "chunk_index": 2}, {"cherries"}),
        ({"$or": [{"author": "Ann"}, {"year": 2021}]}, {"apples", "bananas"}),
        ({"$and": [{"source": "a.txt"}, {"$or": [{"chunk_index": 0}, {"author": "Cat"}]}]}, {"apples", "cherries"}),
        ({"nope": "x"}, set()),
    ],
)
def test_every_filter_operator(make_store, filters, expected):
    store = _fruit_store(make_store)

    assert _texts(store.similarity_search([1.0, 1.0, 1.0], k=10, filters=filters)) == expected


def test_same_id_twice_overwrites(make_store):
    store = make_store()
    doc = _doc("v1", doc_id="5b1f4c1e-0000-4000-8000-000000000001", source="a.txt")
    store.add_documents([doc], [[1.0, 0.0, 0.0]])
    doc.content = "v2"
    store.add_documents([doc], [[1.0, 0.0, 0.0]])

    assert store.get_collection_stats()["count"] == 1
    assert _texts(store.similarity_search([1.0, 0.0, 0.0], k=5)) == {"v2"}


def test_ids_that_are_not_uuids_are_kept_and_deletable(make_store):
    store = make_store()
    store.add_documents([_doc("one", doc_id="doc-1"), _doc("two", doc_id="doc-2")], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    assert store.similarity_search([1.0, 0.0, 0.0], k=1)[0][0].doc_id == "doc-1"
    store.delete_documents(["doc-1"])
    assert _texts(store.similarity_search([1.0, 0.0, 0.0], k=5)) == {"two"}


def test_point_ids_are_stable_and_keep_real_uuids():
    real = "5b1f4c1e-0000-4000-8000-000000000001"
    assert point_id(real) == real
    assert point_id("doc-1") == point_id("doc-1") != point_id("doc-2")
    uuid.UUID(point_id("doc-1"))


def test_delete_purge_and_stats(make_store):
    store = _fruit_store(make_store)
    store.delete_documents([FRUIT[1][0].doc_id])
    stats = store.get_collection_stats()
    assert (stats["count"], stats["dimension"], stats["collection"]) == (2, 3, store.collection_name)

    store.purge_all()

    assert store.get_collection_stats()["count"] == 0
    store.add_documents([FRUIT[0][0]], [FRUIT[0][1]])
    assert store.get_collection_stats()["count"] == 1


def test_empty_collection_returns_nothing(make_store):
    assert make_store().similarity_search([1.0, 0.0, 0.0], k=3) == []


def test_none_values_are_dropped_and_nested_values_kept(make_store):
    store = make_store()
    store.add_documents([_doc("x", source="a.txt", missing=None, tags=["a", "b"], extra={"k": 1})], [[1.0, 0.0, 0.0]])

    meta = store.similarity_search([1.0, 0.0, 0.0], k=1)[0][0].metadata

    assert "missing" not in meta
    assert (meta["tags"], meta["extra"]) == (["a", "b"], {"k": 1})


def test_mismatched_lengths_are_an_error(make_store):
    with pytest.raises(VectorStoreError, match="2 documents but 1 embeddings"):
        make_store().add_documents([_doc("a"), _doc("b")], [[1.0, 0.0, 0.0]])


def test_reopening_with_another_dimension_names_both(make_store, tmp_path):
    first = make_store(collection="dims", path=tmp_path / "dims")
    first.close()

    with pytest.raises(VectorStoreError, match="768.*3"):
        make_store(collection="dims", dimension=768, path=tmp_path / "dims")


def test_data_survives_a_reopen_on_disk(tmp_path):
    path = str(tmp_path / "q")
    store = QdrantStore(collection_name="keep", dimension=3, path=path)
    store.add_documents([FRUIT[0][0]], [FRUIT[0][1]])
    store.close()

    again = QdrantStore(collection_name="keep", dimension=3, path=path)
    try:
        assert _texts(again.similarity_search([1.0, 0.0, 0.0], k=1)) == {"apples"}
    finally:
        again.close()


def test_a_folder_in_use_gives_a_clear_error(tmp_path):
    path = str(tmp_path / "busy")
    first = QdrantStore(collection_name="c", dimension=3, path=path)
    try:
        with pytest.raises(VectorStoreError, match="RAGFUSE_VECTOR_STORE_QDRANT_URL"):
            QdrantStore(collection_name="c", dimension=3, path=path)
    finally:
        first.close()


def test_close_twice_is_fine(tmp_path):
    store = QdrantStore(collection_name="c", dimension=3, path=str(tmp_path / "q"))
    store.close()
    store.close()


# ---- registry and config ----------------------------------------------------

from ragfuse.providers.registry import create_vector_store


class _Embeddings:
    def get_dimension(self):
        return 3


def test_registry_opens_a_local_folder_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    store = create_vector_store(RAGConfig(vector_store={"provider": "qdrant", "collection": "notes"}), _Embeddings())
    try:
        assert (store.collection_name, store.dimension) == ("notes", 3)
        assert (tmp_path / "qdrant_db").is_dir()
    finally:
        store.close()


def test_registry_reads_url_key_and_path_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    captured = {}

    class _Client:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def collection_exists(self, name):
            return True

        def get_collection(self, name):
            from types import SimpleNamespace
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3))))

        def close(self):
            pass

    monkeypatch.setattr(qdrant_store, "QdrantClient", _Client)
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_PROVIDER", "qdrant")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_QDRANT_URL", "https://xyz.cloud.qdrant.io:6333")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_QDRANT_API_KEY", "qk-test")

    cfg = RAGConfig.from_sources()
    create_vector_store(cfg, _Embeddings()).close()

    assert captured == {"url": "https://xyz.cloud.qdrant.io:6333", "api_key": "qk-test"}

    monkeypatch.delenv("RAGFUSE_VECTOR_STORE_QDRANT_URL")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_QDRANT_PATH", "/data/q")
    assert RAGConfig.from_sources().vector_store.qdrant_path == "/data/q"
