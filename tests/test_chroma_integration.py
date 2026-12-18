# tests/test_chroma_integration.py
"""ChromaStore against a real on-disk Chroma database (no network, tiny fake embeddings)."""
import pytest
from langchain_core.embeddings import Embeddings

from ragfuse.models import Document
from ragfuse.retrievers.chroma import ChromaStore


class _CharEmbeddings(Embeddings):
    """Deterministic 8-dimension vectors from character counts."""

    def _vec(self, text):
        v = [0.0] * 8
        for ch in text.lower():
            v[ord(ch) % 8] += 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    return ChromaStore(
        embedding_model=_CharEmbeddings(),
        collection_name="ragfuse-test",
        persist_directory=str(tmp_path / "db"),
    )


def _add(store):
    docs = [
        Document("apples are red", {"source": "fruit.txt"}, doc_id="a"),
        Document("bananas are yellow", {"source": "fruit.txt"}, doc_id="b"),
        Document("rust has a borrow checker", {"source": "code.txt"}, doc_id="c"),
    ]
    store.add_documents(docs, embeddings=[[0.0]] * len(docs))


def test_add_search_and_filter(store):
    _add(store)

    hits = store.similarity_search(_CharEmbeddings().embed_query("apples"), k=3)
    filtered = store.similarity_search(
        _CharEmbeddings().embed_query("apples"), k=3, filters={"source": "code.txt"}
    )

    assert len(hits) == 3
    assert [d.content for d, _ in filtered] == ["rust has a borrow checker"]


def test_delete_and_clear(store):
    _add(store)

    store.delete_documents(["a"])
    assert store.get_collection_stats()["count"] == 2

    store.clear()
    assert store.get_collection_stats()["count"] == 0

    # The store stays usable after a purge.
    _add(store)
    assert store.get_collection_stats()["count"] == 3


def test_two_key_filter_matches_one_chunk(store):
    # The README's `--filter source=... --filter chunk_index=0` builds a dict
    # with two keys; Chroma only accepts one key unless they sit under $and.
    docs = [
        Document("alpha one", {"source": "a.txt", "chunk_index": 0}, doc_id="a0"),
        Document("alpha two", {"source": "a.txt", "chunk_index": 1}, doc_id="a1"),
        Document("beta one", {"source": "b.txt", "chunk_index": 0}, doc_id="b0"),
    ]
    store.add_documents(docs, embeddings=[[0.0]] * len(docs))

    hits = store.similarity_search(
        _CharEmbeddings().embed_query("alpha"),
        k=10,
        filters={"source": "a.txt", "chunk_index": 0},
    )

    assert [d.content for d, _ in hits] == ["alpha one"]


def test_adding_the_same_chunks_twice_keeps_the_count(store):
    _add(store)
    _add(store)

    assert store.get_collection_stats()["count"] == 3
