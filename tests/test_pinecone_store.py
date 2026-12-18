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
