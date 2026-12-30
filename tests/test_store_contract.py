# tests/test_store_contract.py
"""
What every vector store must do the same way: filters, and replacing a file.

Chroma and Qdrant run embedded, so they always run. Weaviate and PostgreSQL join
when RAGFUSE_TEST_WEAVIATE_URL and RAGFUSE_TEST_PGVECTOR_URL are set.
"""
import os
import uuid

import pytest

from ragfuse.models import Document
from tests.test_pipeline import _pipeline

WEAVIATE_URL = os.getenv("RAGFUSE_TEST_WEAVIATE_URL")
PGVECTOR_URL = os.getenv("RAGFUSE_TEST_PGVECTOR_URL")


def _vector(text):
    v = [0.1] * 4
    for ch in text:
        v[ord(ch) % 4] += 1.0
    return v


class _Embeddings:
    def embed_documents(self, texts):
        return [_vector(t) for t in texts]

    def embed_query(self, text):
        return _vector(text)


def _chroma(tmp_path, name):
    pytest.importorskip("chromadb")
    from ragfuse.retrievers.chroma import ChromaStore

    return ChromaStore(embedding_model=_Embeddings(), collection_name=name, persist_directory=str(tmp_path / "chroma"))


def _qdrant(tmp_path, name):
    pytest.importorskip("qdrant_client")
    from ragfuse.retrievers.qdrant_store import QdrantStore

    return QdrantStore(collection_name=name, dimension=4, path=str(tmp_path / "qdrant"))


def _weaviate(tmp_path, name):
    from ragfuse.retrievers.weaviate_store import WeaviateStore

    return WeaviateStore(url=WEAVIATE_URL, collection_name=f"RAGFuse_{name}")


def _pgvector(tmp_path, name):
    from ragfuse.retrievers.pgvector_store import PgVectorStore

    return PgVectorStore(url=PGVECTOR_URL, collection_name=name, dimension=4)


@pytest.fixture(
    params=[
        _chroma,
        _qdrant,
        pytest.param(_weaviate, marks=pytest.mark.skipif(not WEAVIATE_URL, reason="set RAGFUSE_TEST_WEAVIATE_URL")),
        pytest.param(_pgvector, marks=pytest.mark.skipif(not PGVECTOR_URL, reason="set RAGFUSE_TEST_PGVECTOR_URL")),
    ],
    ids=["chroma", "qdrant", "weaviate", "pgvector"],
)
def store(request, tmp_path):
    s = request.param(tmp_path, f"t_{uuid.uuid4().hex[:12]}")
    yield s
    if request.param is _weaviate:
        s.client.collections.delete(s.collection_name)
    elif request.param is _pgvector:
        s.conn.execute(f'DROP TABLE "{s.table}"')
    s.close()


# ---- filters --------------------------------------------------------------------

CHUNKS = [  # "b" has no tag, "d" has no year; no chunk has "nope"
    ("a", {"source": "a.txt", "tag": "draft", "year": 2020, "score": 1.5, "done": True}),
    ("b", {"source": "b.txt", "year": 2021, "score": 2.0, "done": False}),
    ("c", {"source": "c.txt", "tag": "final", "year": 2022, "score": 2.5, "done": False}),
    ("d", {"source": "d.txt", "tag": "draft"}),
]


@pytest.mark.parametrize(
    "where, expected",
    [
        ({"tag": "draft"}, "ad"),
        ({"done": True}, "a"),
        ({"year": 2021}, "b"),
        ({"year": 2021.0}, "b"),
        ({"score": 2}, "b"),
        ({"year": {"$gt": 2020}}, "bc"),
        ({"score": {"$lt": 2}}, "a"),
        ({"score": {"$lte": 2}}, "ab"),
        ({"tag": {"$in": ["final", "other"]}}, "c"),
        ({"year": {"$in": [2020, 2022.0]}}, "ac"),
        # A chunk without the field differs from every value.
        ({"tag": {"$ne": "draft"}}, "bc"),
        ({"tag": {"$nin": ["draft", "other"]}}, "bc"),
        ({"year": {"$ne": 2020}}, "bcd"),
        ({"done": {"$ne": True}}, "bcd"),
        # A field no chunk has.
        ({"nope": "x"}, ""),
        ({"nope": {"$in": ["x"]}}, ""),
        ({"nope": {"$gt": 1}}, ""),
        ({"nope": {"$ne": "x"}}, "abcd"),
        ({"nope": {"$nin": ["x"]}}, "abcd"),
        ({"$or": [{"tag": "final"}, {"nope": "x"}]}, "c"),
        ({"$or": [{"tag": "final"}, {"nope": {"$ne": "x"}}]}, "abcd"),
        ({"$and": [{"tag": "draft"}, {"nope": {"$ne": "x"}}]}, "ad"),
        ({"tag": "draft", "nope": "x"}, ""),
        ({"$or": [{"$and": [{"tag": "draft"}, {"nope": "x"}]}, {"$and": [{"year": 2022}, {"nope": {"$ne": 1}}]}]}, "c"),
        # A value of another type equals nothing.
        ({"tag": 5}, ""),
        ({"year": "2020"}, ""),
        ({"tag": {"$ne": 5}}, "abcd"),
        ({"tag": {"$gt": 1}}, ""),
    ],
    ids=str,
)
def test_a_filter_means_the_same_on_every_store(store, where, expected):
    docs = [Document(text, dict(meta), doc_id=str(uuid.uuid4()), source=meta["source"]) for text, meta in CHUNKS]
    store.add_documents(docs, [_vector(text) for text, _ in CHUNKS])

    found = store.similarity_search(_vector("abcd"), k=10, filters=where)

    assert "".join(sorted(d.content for d, _ in found)) == expected


WHOLE = [-2, -1, 0, 1, 2020, 2021]
DECIMAL = [-1.5, -0.5, 0.5, 2.0, 2020.5]

COMPARE = {
    "$eq": lambda v, bound: v == bound,
    "$ne": lambda v, bound: v != bound,
    "$gt": lambda v, bound: v > bound,
    "$gte": lambda v, bound: v >= bound,
    "$lt": lambda v, bound: v < bound,
    "$lte": lambda v, bound: v <= bound,
    "$in": lambda v, bound: v in bound,
    "$nin": lambda v, bound: v not in bound,
}


@pytest.mark.parametrize("stored", [WHOLE, DECIMAL, WHOLE + DECIMAL], ids=["whole", "decimal", "mixed"])
@pytest.mark.parametrize("op", COMPARE)
def test_a_decimal_compares_with_whole_numbers_and_decimals(store, op, stored):
    docs = [Document(f"v{v}", {"n": v}, doc_id=str(uuid.uuid4()), source="n.txt") for v in stored]
    docs.append(Document("no field", {"other": 1}, doc_id=str(uuid.uuid4()), source="n.txt"))
    store.add_documents(docs, [_vector(d.content) for d in docs])
    bounds = [2020.5, 0.5, -0.5, -1.5, 3.25, 2020.0, 2020]
    if op in ("$in", "$nin"):
        bounds = [[2020.5], [-1.5, 0.5], [2020, 2020.5], [3.25], [-0.5, 1]]

    wrong = {}
    for bound in bounds:
        found = {d.content for d, _ in store.similarity_search(_vector("n"), k=50, filters={"n": {op: bound}})}
        expected = {f"v{v}" for v in stored if COMPARE[op](v, bound)} | ({"no field"} if op in ("$ne", "$nin") else set())
        if found != expected:
            wrong[str(bound)] = {"extra": sorted(found - expected), "missing": sorted(expected - found)}

    assert wrong == {}


def test_numbers_come_back_as_they_were_stored(store):
    values = [2020, 2020.5, -3, 0]
    docs = [Document(f"v{v}", {"source": "n.txt", "n": v}, doc_id=str(uuid.uuid4()), source="n.txt") for v in values]
    store.add_documents(docs, [_vector(d.content) for d in docs])

    found = {d.content: d.metadata["n"] for d, _ in store.similarity_search(_vector("v"), k=10)}

    assert found == {f"v{v}": v for v in values}
    assert [type(found[f"v{v}"]) for v in values] == [int, float, int, int]


def test_the_page_and_the_spots_come_back_and_the_page_can_be_filtered(store):
    spots = '[{"page": 2, "box": [0.1, 0.25, 0.9, 0.3]}]'
    docs = [
        Document("one", {"source": "a.pdf", "page": 1}, doc_id=str(uuid.uuid4()), source="a.pdf"),
        Document("two", {"source": "a.pdf", "page": 2, "last_page": 3, "spots": spots}, doc_id=str(uuid.uuid4()), source="a.pdf"),
        Document("txt", {"source": "b.txt"}, doc_id=str(uuid.uuid4()), source="b.txt"),
    ]
    store.add_documents(docs, [_vector(d.content) for d in docs])

    [(found, _)] = store.similarity_search(_vector("x"), k=10, filters={"page": 2})

    assert found.content == "two"
    assert (found.metadata["page"], found.metadata["last_page"], found.metadata["spots"]) == (2, 3, spots)


def test_a_decimal_works_inside_and_and_or(store):
    docs = [Document(text, dict(meta), doc_id=str(uuid.uuid4()), source=meta["source"]) for text, meta in CHUNKS]
    store.add_documents(docs, [_vector(text) for text, _ in CHUNKS])

    def found(where):
        return "".join(sorted(d.content for d, _ in store.similarity_search(_vector("abcd"), k=10, filters=where)))

    assert found({"year": {"$gte": 2020.5, "$lt": 2021.5}}) == "b"
    assert found({"$or": [{"year": {"$lt": 2020.5}}, {"$and": [{"done": False}, {"year": {"$gte": 2021.5}}]}]}) == "ac"


# ---- deleting one source ----------------------------------------------------------

def _stored(store):
    return sorted((d.metadata["source"], d.content) for d, _ in store.similarity_search(_vector("x"), k=50))


def test_delete_source_matches_the_exact_name_and_counts(store):
    names = ["team notes.txt", "notes.txt", "Notes.txt", "notes.txt.bak", "a/notes.txt"]
    docs = [Document(f"{n} {i}", {"source": n}, doc_id=str(uuid.uuid4()), source=n) for n in names for i in range(2)]
    store.add_documents(docs, [_vector(d.content) for d in docs])
    keep = docs[2]
    assert keep.source == "notes.txt"

    assert store.delete_source("notes.txt", keep_ids={keep.doc_id}) == 1
    assert store.delete_source("notes.txt", keep_ids={keep.doc_id}) == 0
    assert store.delete_source("never stored.txt") == 0

    assert _stored(store) == sorted((d.source, d.content) for d in docs if d is not docs[3])


# ---- ingesting an edited file again -------------------------------------------------

def test_an_edited_file_replaces_its_old_passages(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    notes, other = tmp_path / "notes.txt", tmp_path / "other.txt"
    notes.write_text("The office opens at nine.", encoding="utf-8")
    other.write_text("Lunch is at noon.", encoding="utf-8")
    pipe = _pipeline()
    pipe.embedding_provider, pipe.vector_store = _Embeddings(), store
    first = pipe.add_documents(["notes.txt", "other.txt", "a sentence typed by hand"])

    notes.write_text("The office opens at ten.", encoding="utf-8")
    second = pipe.add_documents(["./notes.txt", "another sentence"])
    third = pipe.add_documents(["notes.txt"])

    assert (first["chunks_removed"], second["chunks_removed"], third["chunks_removed"]) == (0, 1, 0)
    assert _stored(store) == [
        ("inline", "a sentence typed by hand"),
        ("inline", "another sentence"),
        ("notes.txt", "The office opens at ten."),
        ("other.txt", "Lunch is at noon."),
    ]


def test_copies_left_by_1_0_are_replaced(store, tmp_path, monkeypatch):
    # 1.0 gave every chunk a random ID, so each ingest of a file added a copy.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("The office opens at nine.", encoding="utf-8")
    copies = [Document("The office opens at nine.", {"source": "notes.txt"}, doc_id=str(uuid.uuid4())) for _ in range(3)]
    store.add_documents(copies, [_vector(d.content) for d in copies])
    pipe = _pipeline()
    pipe.embedding_provider, pipe.vector_store = _Embeddings(), store

    report = pipe.add_documents(["notes.txt"])

    assert report["chunks_removed"] == 3
    assert _stored(store) == [("notes.txt", "The office opens at nine.")]
