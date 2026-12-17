# tests/test_chroma_store.py
from typing import Any, Dict, List, Tuple


from ragfuse.retrievers.chroma import ChromaStore
from ragfuse.models import Document

class _FakeChroma:
    def __init__(self):
        self._docs = []
        self._ids = []
        self.last_query = None

    def add_documents(self, docs, ids=None, **kwargs):  # <-- accept ids / kwargs
        self._docs.extend(docs)
        if ids:
            self._ids.extend(ids or [])

    def similarity_search_by_vector(self, embedding, k=5, filter=None):
        # record what was asked for assertions
        self.last_query = {"embedding": embedding, "k": k, "filter": filter}
        # simple filter by metadata.source (stores receive the normalized {"$eq": ...} form)
        wanted = (filter or {}).get("source", {}).get("$eq")
        out = [d for d in self._docs if not filter or d.metadata.get("source") == wanted]
        return out[:k]

    # optional, some code calls persist()
    def persist(self):  # no-op for fake
        pass

def test_chroma_add_and_search(monkeypatch, tmp_path):
    # patch the imported Chroma symbol to our fake backend
    monkeypatch.setattr("ragfuse.retrievers.chroma.Chroma", lambda **kw: _FakeChroma())

    class _FakeEmbeddings:
        pass

    store = ChromaStore(
        embedding_model=_FakeEmbeddings(),
        collection_name="t",
        persist_directory=str(tmp_path / "db"),
    )

    docs = [
        Document(content="doc1", metadata={"source": "s.txt"}),
        Document(content="doc2", metadata={"source": "s.txt"}),
    ]
    store.add_documents(docs, embeddings=[[0.1, 0.2], [0.2, 0.3]])

    res: List[Tuple[Document, float]] = store.similarity_search(
        query_embedding=[0.9, 0.8],
        k=2,
        filters={"source": "s.txt"},
    )

    assert len(res) == 2
    d0, _ = res[0]
    assert isinstance(d0, Document)
    assert d0.content == "doc1"

    backend = store.db  # our _FakeChroma
    assert backend.last_query["filter"] == {"source": {"$eq": "s.txt"}}
    assert backend.last_query["k"] == 2
