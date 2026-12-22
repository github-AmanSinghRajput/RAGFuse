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


# ---- stable chunk IDs (issue #5) ----------------------------------------------

import uuid as _uuid

from ragfuse.pipeline import assign_chunk_ids


class _UpsertStore(_Store):
    """Keeps one row per ID, like Chroma, Pinecone and Weaviate do."""

    def __init__(self):
        super().__init__()
        self.rows = {}

    def add_documents(self, documents, embeddings):
        for doc in documents:
            self.rows[doc.doc_id or str(_uuid.uuid4())] = doc


def test_ingesting_the_same_file_twice_keeps_the_chunk_count(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("RAGFuse answers questions about your documents. " * 30, encoding="utf-8")
    pipe = _pipeline()
    pipe.vector_store = _UpsertStore()

    first = pipe.add_documents([str(notes)])
    pipe.add_documents([str(notes)])

    assert first["chunks_indexed"] > 1
    assert len(pipe.vector_store.rows) == first["chunks_indexed"]


def test_chunk_ids_are_uuids_and_depend_on_the_source():
    docs = [Document("same text", {"source": "a.txt"}), Document("same text", {"source": "b.txt"})]

    assign_chunk_ids(docs)

    assert docs[0].doc_id != docs[1].doc_id
    assert all(_uuid.UUID(d.doc_id) for d in docs)


def test_repeated_text_in_one_source_keeps_every_chunk():
    docs = [Document("boilerplate", {"source": "a.txt"}) for _ in range(3)]

    assign_chunk_ids(docs)

    assert len({d.doc_id for d in docs}) == 3


def test_an_edit_elsewhere_keeps_the_other_chunk_ids():
    before = [Document(t, {"source": "a.txt", "chunk_index": i}) for i, t in enumerate(["A", "B", "C"])]
    after = [Document(t, {"source": "a.txt", "chunk_index": i}) for i, t in enumerate(["A", "new", "B", "C"])]

    assign_chunk_ids(before)
    assign_chunk_ids(after)

    assert {d.content: d.doc_id for d in before}.items() <= {d.content: d.doc_id for d in after}.items()


def test_a_given_doc_id_is_kept():
    docs = [Document("text", {"source": "a.txt"}, doc_id="mine")]

    assign_chunk_ids(docs)

    assert docs[0].doc_id == "mine"


def test_upload_name_decides_the_id_not_the_temp_path(tmp_path):
    first, second = tmp_path / "tmp1.txt", tmp_path / "tmp2.txt"
    for path in (first, second):
        path.write_text("Quarterly report text.", encoding="utf-8")
    pipe = _pipeline()
    pipe.vector_store = _UpsertStore()

    pipe.add_documents([str(first)], source_names={str(first): "report.txt"})
    pipe.add_documents([str(second)], source_names={str(second): "report.txt"})

    assert len(pipe.vector_store.rows) == 1


def test_the_same_file_twice_in_one_call_is_stored_once(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("RAGFuse answers questions about your documents. " * 30, encoding="utf-8")
    pipe = _pipeline()
    pipe.vector_store = _UpsertStore()

    report = pipe.add_documents([str(notes), str(notes)])

    assert len(pipe.vector_store.rows) == report["chunks_indexed"]
    assert report["documents_ingested"] == 2


def test_the_same_file_twice_in_one_call_works_on_real_chroma(tmp_path, monkeypatch):
    # Chroma refuses an upsert that repeats an ID, so the pipeline must send each chunk once.
    from tests.test_chroma_integration import _CharEmbeddings
    from ragfuse.retrievers.chroma import ChromaStore

    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    notes = tmp_path / "notes.txt"
    notes.write_text("RAGFuse answers questions about your documents. " * 30, encoding="utf-8")
    pipe = _pipeline()
    pipe.vector_store = ChromaStore(
        embedding_model=_CharEmbeddings(), collection_name="twice", persist_directory=str(tmp_path / "db")
    )

    report = pipe.add_documents([str(notes), str(notes), "hi", "hi"])

    stored = pipe.vector_store.db._collection.count()
    pipe.vector_store.close()
    assert stored == report["chunks_indexed"]
    assert report["documents_ingested"] == 4


def test_keyword_overrides_keep_settings_the_user_never_set(monkeypatch):
    # Claude and Gemini pick their own model and token limit only for settings left unset,
    # so merging overrides into a config must not mark every default as chosen.
    import ragfuse.pipeline as pipeline_module

    seen = {}
    monkeypatch.setattr(pipeline_module, "create_embedding_provider", lambda cfg: _Embeddings())
    monkeypatch.setattr(pipeline_module, "create_vector_store", lambda cfg, emb: _Store())
    monkeypatch.setattr(pipeline_module, "create_llm_provider", lambda cfg: seen.setdefault("llm", cfg.llm) and _LLM())

    pipe = RAGPipeline(RAGConfig(llm={"provider": "anthropic"}), processing={"chunk_size": 300})

    assert pipe.config.processing.chunk_size == 300
    assert seen["llm"].provider == "anthropic"
    assert {"model", "max_tokens"}.isdisjoint(seen["llm"].model_fields_set)


def test_keyword_overrides_keep_settings_assigned_after_building_the_config(monkeypatch):
    import ragfuse.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "create_embedding_provider", lambda cfg: _Embeddings())
    monkeypatch.setattr(pipeline_module, "create_vector_store", lambda cfg, emb: _Store())
    monkeypatch.setattr(pipeline_module, "create_llm_provider", lambda cfg: _LLM())
    cfg = RAGConfig()
    cfg.llm.provider = "ollama"
    cfg.llm.model = "qwen2.5:7b-instruct"

    pipe = RAGPipeline(cfg, processing={"chunk_size": 300})

    assert (pipe.config.llm.provider, pipe.config.llm.model) == ("ollama", "qwen2.5:7b-instruct")
    assert "model" in pipe.config.llm.model_fields_set
    assert pipe.config.llm is not cfg.llm  # the pipeline's config is its own copy


def test_a_failing_llm_setup_closes_the_store_it_opened(monkeypatch):
    # Embedded Qdrant locks its folder; leaving the store open would block the retry.
    import ragfuse.pipeline as pipeline_module
    from ragfuse.models import ConfigurationError

    class _ClosingStore(_Store):
        closed = False

        def close(self):
            self.closed = True

    store = _ClosingStore()

    def _no_key(cfg):
        raise ConfigurationError("Gemini needs an API key.")

    monkeypatch.setattr(pipeline_module, "create_embedding_provider", lambda cfg: _Embeddings())
    monkeypatch.setattr(pipeline_module, "create_vector_store", lambda cfg, emb: store)
    monkeypatch.setattr(pipeline_module, "create_llm_provider", _no_key)

    with pytest.raises(ConfigurationError, match="API key"):
        RAGPipeline(RAGConfig(llm={"provider": "gemini"}))

    assert store.closed


# ---- replacing a file that was ingested before ----------------------------------------

import logging
from pathlib import Path

import pytest



class _ReplacingStore(_UpsertStore):
    """Rows by ID, as on every real store, plus delete_source."""

    def delete_source(self, source, keep_ids=()):
        stale = [i for i, d in self.rows.items() if d.metadata["source"] == source and i not in keep_ids]
        for i in stale:
            del self.rows[i]
        return len(stale)

    def texts(self):
        return sorted((d.metadata["source"], d.content) for d in self.rows.values())


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _pipeline()
    p.vector_store = _ReplacingStore()
    return p


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_the_source_stays_the_path_as_it_was_typed(pipe, tmp_path):
    # Filters such as --filter source=/full/path/a.txt rely on it.
    full = str(_write(tmp_path / "a.txt", "text"))

    pipe.add_documents([full])

    assert pipe.vector_store.texts() == [(full, "text")]


@pytest.mark.parametrize("before", ["a.txt", "./a.txt", "{full}", "{linked}"])
@pytest.mark.parametrize("after", ["a.txt", "./a.txt", "{full}"])
def test_an_edit_replaces_the_old_passages_whichever_way_the_path_is_typed(pipe, tmp_path, monkeypatch, before, after):
    # {linked} is the same folder reached through a link, like /tmp on a Mac.
    real, link = tmp_path / "real", tmp_path / "link"
    real.mkdir()
    link.symlink_to(real)
    monkeypatch.chdir(real)
    where = {"full": real.resolve() / "a.txt", "linked": link / "a.txt"}
    before, after = before.format(**where), after.format(**where)
    _write(real / "a.txt", "old")
    pipe.add_documents([before])

    _write(real / "a.txt", "new")
    report = pipe.add_documents([after])

    texts = [t for _, t in pipe.vector_store.texts()]
    if before == str(where["linked"]):
        assert "new" in texts  # the old spelling can't be known, so at least nothing is lost
    else:
        assert (texts, report["chunks_removed"]) == (["new"], 1)


def test_one_file_spelled_two_ways_in_one_call_is_stored_once(pipe, tmp_path):
    full = _write(tmp_path / "a.txt", "text")

    pipe.add_documents(["a.txt", str(full)])

    assert pipe.vector_store.texts() == [("a.txt", "text")]


def test_two_uploads_with_one_name_in_the_same_call_both_stay(pipe, tmp_path):
    one, two = _write(tmp_path / "tmp1.txt", "first"), _write(tmp_path / "tmp2.txt", "second")
    names = {str(one): "report.txt", str(two): "report.txt"}

    pipe.add_documents([str(one), str(two)], source_names=names)
    assert pipe.vector_store.texts() == [("report.txt", "first"), ("report.txt", "second")]

    pipe.add_documents([str(two)], source_names=names)
    assert pipe.vector_store.texts() == [("report.txt", "second")]


def test_an_upload_never_touches_a_file_of_the_servers_own(pipe, tmp_path):
    upload = _write(tmp_path / "tmp1.txt", "upload")
    pipe.vector_store.add_documents([Document("mine", {"source": "tmp1.txt"}, doc_id="mine")], [[1.0, 1.0]])

    pipe.add_documents([str(upload)], source_names={str(upload): "report.txt"})

    assert ("tmp1.txt", "mine") in pipe.vector_store.texts()


def test_text_typed_by_hand_is_never_replaced(pipe):
    pipe.add_documents(["first note"])

    report = pipe.add_documents(["second note"])

    assert [t for _, t in pipe.vector_store.texts()] == ["first note", "second note"]
    assert report["chunks_removed"] == 0


def test_an_emptied_text_file_loses_its_passages(pipe, tmp_path):
    pipe.add_documents([str(_write(tmp_path / "a.txt", "old"))])

    report = pipe.add_documents([str(_write(tmp_path / "a.txt", ""))])

    assert pipe.vector_store.rows == {}
    assert (report["documents_ingested"], report["chunks_indexed"], report["chunks_removed"]) == (0, 0, 1)


def test_a_pdf_that_yields_no_text_keeps_its_passages_and_says_so(pipe, tmp_path, monkeypatch, caplog):
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(b"%PDF-1.4")
    pages = [Document("page one", {"source": "scan.pdf"})]
    monkeypatch.setattr(pipe, "_process_source", lambda src: [Document(d.content, dict(d.metadata)) for d in pages])
    pipe.add_documents(["scan.pdf"])

    pages.clear()
    with caplog.at_level(logging.WARNING, logger="ragfuse.pipeline"):
        report = pipe.add_documents(["scan.pdf"])

    assert pipe.vector_store.texts() == [("scan.pdf", "page one")]
    assert report["chunks_removed"] == 0
    assert "scan.pdf: no text could be read" in caplog.text


def test_a_failed_write_deletes_nothing(pipe, tmp_path, monkeypatch):
    _write(tmp_path / "a.txt", "old")
    pipe.add_documents(["a.txt"])

    def fail(*args):
        raise RuntimeError("store is down")

    monkeypatch.setattr(pipe.vector_store, "add_documents", fail)
    with pytest.raises(RuntimeError):
        _write(tmp_path / "a.txt", "new")
        pipe.add_documents(["a.txt"])

    assert pipe.vector_store.texts() == [("a.txt", "old")]


def test_a_store_without_delete_source_still_works(tmp_path):
    pipe = _pipeline()

    assert pipe.add_documents([str(_write(tmp_path / "a.txt", "text"))])["chunks_removed"] == 0


@pytest.mark.parametrize(
    "settings, asked, sent",
    [({}, None, 0.5), ({"weaviate_hybrid_alpha": 0.2}, None, 0.2), ({"weaviate_hybrid_alpha": 0.2, "hybrid_alpha": 0.0}, None, 0.0),
     ({"hybrid_alpha": 0.8}, 0.0, 0.0)],
)
def test_the_hybrid_balance_comes_from_the_call_then_the_settings(settings, asked, sent):
    pipe = _pipeline()
    pipe.config = RAGConfig(vector_store=settings)
    seen = {}

    class _Hybrid(_Store):
        supports_hybrid = True

        def similarity_search(self, query_embedding, k=5, filters=None, **kwargs):
            seen.update(kwargs)
            return []

    pipe.vector_store = _Hybrid()
    pipe.ask("q", hybrid=True, alpha=asked)

    assert seen["alpha"] == sent
