# tests/test_pipeline.py
from ragfuse.config import RAGConfig
from ragfuse.models import Document, LLMResponse
from ragfuse.pipeline import RAGPipeline
from ragfuse.utils.processors import DocxProcessor, PDFProcessor, TextProcessor


class _Embeddings:
    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class _Store:
    def __init__(self):
        self.docs = []

    def add_documents(self, documents, embeddings):
        self.docs.extend(documents)

    def similarity_search(self, query_embedding, k=5, filters=None):
        return [(d, 1.0) for d in self.docs[:k]]


class _LLM:
    def generate_response(self, question, docs, **kwargs):
        return LLMResponse(text=f"answer to {question}", model_name="qwen2.5:7b-instruct")


def _pipeline(provider="ollama"):
    pipe = object.__new__(RAGPipeline)
    pipe.config = RAGConfig(llm={"provider": provider, "model": "qwen2.5:7b-instruct"})
    pipe.embedding_provider = _Embeddings()
    pipe.vector_store = _Store()
    pipe.llm = _LLM()
    pipe.text_processor = TextProcessor(200, 20)
    pipe.pdf_processor = PDFProcessor(200, 20)
    pipe.docx_processor = DocxProcessor(200, 20)
    return pipe


def test_answer_metadata_names_the_configured_llm_provider():
    pipe = _pipeline("ollama")
    pipe.add_documents(["RAGFuse answers questions about your documents."])

    resp = pipe.ask("What does RAGFuse do?")

    assert resp.metadata == {"llm_model": "qwen2.5:7b-instruct", "provider": "ollama"}


def test_long_inline_text_is_ingested_instead_of_crashing():
    pipe = _pipeline()
    text = "RAGFuse " * 2000  # far longer than any file name the OS accepts

    report = pipe.add_documents([text])

    assert report["chunks_indexed"] > 1
    assert all(d.metadata["source"] == "inline" for d in pipe.vector_store.docs)


def test_text_processor_handles_long_inline_text():
    chunks = TextProcessor(200, 20).process("word " * 2000)
    assert len(chunks) > 1


def test_source_names_replace_temporary_upload_paths(tmp_path):
    pipe = _pipeline()
    upload = tmp_path / "tmpab12cd.txt"
    upload.write_text("Quarterly revenue grew.", encoding="utf-8")

    pipe.add_documents([str(upload)], source_names={str(upload): "report.txt"})

    assert [d.metadata["source"] for d in pipe.vector_store.docs] == ["report.txt"]


# ---- hybrid search and alpha ---------------------------------------------

import pytest


class _HybridStore(_Store):
    """Records what the pipeline asks a hybrid-capable store for."""

    supports_hybrid = True

    def __init__(self):
        super().__init__()
        self.calls = []
        self.closed = False

    def similarity_search(self, query_embedding, k=5, filters=None, *, query_text=None, alpha=None):
        self.calls.append({"filters": filters, "query_text": query_text, "alpha": alpha})
        return []

    def close(self):
        self.closed = True


class _PlainStore(_Store):
    """A store without hybrid search; it must never receive query_text/alpha."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def similarity_search(self, query_embedding, k=5, filters=None):
        self.calls.append({"filters": filters})
        return []


def _hybrid_pipeline(store=None, alpha_setting=None):
    pipe = _pipeline()
    if alpha_setting is not None:
        pipe.config = RAGConfig(
            llm={"provider": "ollama", "model": "m"},
            vector_store={"weaviate_hybrid_alpha": alpha_setting},
        )
    pipe.vector_store = store or _HybridStore()
    return pipe


def test_plain_ask_is_vector_only():
    pipe = _hybrid_pipeline()

    pipe.ask("What is RAG?")

    assert pipe.vector_store.calls == [{"filters": None, "query_text": None, "alpha": None}]


def test_alpha_alone_turns_hybrid_on():
    pipe = _hybrid_pipeline()

    pipe.ask("What is RAG?", alpha=0.3)

    assert pipe.vector_store.calls[0]["query_text"] == "What is RAG?"
    assert pipe.vector_store.calls[0]["alpha"] == 0.3


def test_hybrid_flag_uses_the_default_balance():
    pipe = _hybrid_pipeline()

    pipe.ask("What is RAG?", hybrid=True)

    assert pipe.vector_store.calls[0]["alpha"] == 0.5


def test_hybrid_uses_configured_alpha():
    pipe = _hybrid_pipeline(alpha_setting=0.8)

    pipe.ask("What is RAG?", hybrid=True)

    assert pipe.vector_store.calls[0]["alpha"] == 0.8


@pytest.mark.parametrize("alpha", [1.5, -0.1])
def test_alpha_out_of_range_raises(alpha):
    pipe = _hybrid_pipeline()

    with pytest.raises(ValueError, match="alpha"):
        pipe.ask("q", alpha=alpha)
    assert pipe.vector_store.calls == []


def test_alpha_on_store_without_hybrid_is_ignored():
    pipe = _hybrid_pipeline(store=_PlainStore())

    resp = pipe.ask("What is RAG?", hybrid=True, alpha=0.2)

    assert resp.answer == "answer to What is RAG?"
    assert pipe.vector_store.calls == [{"filters": None}]


def test_filters_reach_store_normalized_and_clean():
    pipe = _hybrid_pipeline()

    pipe.ask("q", hybrid=True, filters={"source": "a.txt"})

    assert pipe.vector_store.calls[0]["filters"] == {"source": {"$eq": "a.txt"}}


def test_context_manager_closes_store():
    pipe = _hybrid_pipeline()

    with pipe as same:
        assert same is pipe

    assert pipe.vector_store.closed is True


def test_close_is_safe_for_stores_without_close():
    pipe = _hybrid_pipeline(store=_PlainStore())

    pipe.close()  # must not raise
