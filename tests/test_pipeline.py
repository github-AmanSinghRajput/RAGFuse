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
