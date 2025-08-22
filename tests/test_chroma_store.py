# tests/test_chroma_store.py
import sys, types
from typing import Any, Dict, List, Tuple

# ---- stub optional deps BEFORE importing our code ----
# langchain_chroma
chroma_stub = types.ModuleType("langchain_chroma")
class _StubChroma:
    pass
chroma_stub.Chroma = _StubChroma
sys.modules["langchain_chroma"] = chroma_stub

# langchain_core.documents.Document
lc_docs_mod = types.ModuleType("langchain_core.documents")
class _LCDocument:
    def __init__(self, page_content: str, metadata: dict | None = None):
        self.page_content = page_content
        self.metadata = metadata or {}
lc_docs_mod.Document = _LCDocument
sys.modules["langchain_core.documents"] = lc_docs_mod

# langchain_core.embeddings.Embeddings
lc_emb_mod = types.ModuleType("langchain_core.embeddings")
class _Embeddings:
    pass
lc_emb_mod.Embeddings = _Embeddings
sys.modules["langchain_core.embeddings"] = lc_emb_mod
# -------------------------------------------------------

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
        # simple filter by metadata.source
        out = [d for d in self._docs if not filter or d.metadata.get("source") == filter.get("source")]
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
    assert backend.last_query["filter"] == {"source": "s.txt"}
    assert backend.last_query["k"] == 2
