# tests/test_pinecone_store.py
"""PineconeStore with a stand-in for the pinecone package (no account or network)."""
import importlib
import sys
import types

import pytest

from ragfuse.models import Document


class _Index:
    def __init__(self):
        self.rows = {}

    def upsert(self, vectors, namespace=None):
        for v in vectors:
            self.rows[v["id"]] = v


@pytest.fixture
def store(monkeypatch):
    fake = types.ModuleType("pinecone")
    fake.Pinecone = object
    fake.ServerlessSpec = object
    monkeypatch.setitem(sys.modules, "pinecone", fake)
    monkeypatch.delitem(sys.modules, "ragfuse.retrievers.pinecone_store", raising=False)
    module = importlib.import_module("ragfuse.retrievers.pinecone_store")

    s = object.__new__(module.PineconeStore)
    s.index, s.namespace, s.dimension = _Index(), "ns", 2
    yield s
    sys.modules.pop("ragfuse.retrievers.pinecone_store", None)


def test_upsert_uses_the_chunk_id_so_re_adding_overwrites(store):
    docs = [Document("one", {"source": "a.txt"}, doc_id="id-1"), Document("two", {"source": "a.txt"}, doc_id="id-2")]

    store.add_documents(docs, [[1.0, 0.0], [0.0, 1.0]])
    store.add_documents(docs, [[1.0, 0.0], [0.0, 1.0]])

    assert sorted(store.index.rows) == ["id-1", "id-2"]


def test_delete_source_removes_all_but_the_ids_to_keep(store):
    asked, deleted = [], []

    def query(**kwargs):
        asked.append(kwargs)
        return types.SimpleNamespace(matches=[types.SimpleNamespace(id=f"c{i}") for i in range(2500)])

    store.index.query = query
    store.index.delete = lambda ids, namespace: deleted.append((len(ids), namespace, "c7" in ids))

    assert store.delete_source("a.txt", keep_ids={"c7"}) == 2499

    assert asked[0]["filter"] == {"source": {"$eq": "a.txt"}}
    assert (asked[0]["namespace"], asked[0]["top_k"]) == ("ns", 10_000)
    assert deleted == [(1000, "ns", False), (1000, "ns", False), (499, "ns", False)]  # Pinecone takes 1,000 IDs a call


def test_a_source_too_big_for_one_query_is_reported(store, caplog):
    matches = [types.SimpleNamespace(id=f"c{i}") for i in range(10_000)]
    store.index.query = lambda **kwargs: types.SimpleNamespace(matches=matches)
    store.index.delete = lambda ids, namespace: None

    with caplog.at_level("WARNING", logger="ragfuse.retrievers.pinecone_store"):
        store.delete_source("huge.pdf")

    assert "huge.pdf has over 10000 chunks" in caplog.text
