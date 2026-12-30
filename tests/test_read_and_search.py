# tests/test_read_and_search.py
"""Reading and searching on their own: no LLM and no API key."""
import json

import pytest
from typer.testing import CliRunner

import ragfuse.cli as cli
import ragfuse.pipeline as pipeline_module
from ragfuse.config import RAGConfig
from ragfuse.models import ConfigurationError, Document, DocumentProcessingError
from ragfuse.pipeline import RAGPipeline
from ragfuse.utils import processors
from ragfuse.utils.processors import read_file
from tests.test_ocr import _FakeOCR, _pdf, _picture, needs_ocr

SPOTS = [{"page": 2, "box": [0.1, 0.3, 0.9, 0.4]}]
FOUND = [
    Document("| Pump and fan | 5 years |", {"source": "boiler.pdf", "page": 2, "spots": json.dumps(SPOTS)}),
    Document("Call before 6 pm.", {"source": "help.txt"}),
]


class _Embeddings:
    def embed_query(self, text):
        return [1.0]

    def embed_documents(self, texts):
        return [[1.0] for _ in texts]


class _Store:
    def __init__(self, found=()):
        self.found, self.searches, self.added, self.closed = list(found), [], [], False

    def similarity_search(self, **kwargs):
        self.searches.append(kwargs)
        return [(doc, 0.0) for doc in self.found[: kwargs["k"]]]

    def add_documents(self, docs, embeddings):
        self.added += docs

    def close(self):
        self.closed = True


@pytest.fixture
def store(monkeypatch, tmp_path):
    """A stand-in database with FOUND in it, on a machine where OpenAI is chosen and has no key."""
    store = _Store(FOUND)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAGFUSE_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(pipeline_module, "create_embedding_provider", lambda cfg: _Embeddings())
    monkeypatch.setattr(pipeline_module, "create_vector_store", lambda cfg, emb: store)
    return store


def _run(*args):
    return CliRunner().invoke(cli.app, list(args))


# ---- no key until an answer is needed -------------------------------------------


def test_a_pipeline_reads_and_searches_without_a_key(store):
    with RAGPipeline() as pipe:
        pipe.add_documents(["some text"])
        found = pipe.get_similar_documents("How long is the fan guaranteed?", k=1)

    assert [d.content for d in store.added] == ["some text"]
    assert found == FOUND[:1]


@pytest.mark.parametrize("method", ["ask", "ask_stream"])
def test_a_missing_key_stops_a_question_before_the_search(store, method):
    with RAGPipeline() as pipe:
        with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
            getattr(pipe, method)("q")

        assert store.searches == []
        assert not store.closed  # still good for reading and searching
    assert store.closed


def test_only_questions_need_the_key(store):
    for command in (["search", "q"], ["ingest", "some text"]):
        result = _run(*command)
        assert result.exit_code == 0, result.output


def test_a_question_works_once_the_key_is_there(store, monkeypatch):
    pipe = RAGPipeline()
    with pytest.raises(ConfigurationError):
        pipe.ask("q")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert pipe.llm.client.api_key == "sk-test"


def test_the_llm_is_made_once(store, monkeypatch):
    made = []
    monkeypatch.setattr(pipeline_module, "create_llm_provider", lambda cfg: made.append(cfg) or object())

    pipe = RAGPipeline()
    assert made == []
    assert pipe.llm is pipe.llm
    assert made == [pipe.config]


def test_a_key_in_the_settings_is_enough(monkeypatch):
    from ragfuse.providers.registry import create_llm_provider

    monkeypatch.setenv("OPENAI_API_KEY", "")

    llm = create_llm_provider(RAGConfig(llm={"provider": "openai", "api_key_openai": "sk-from-settings"}))

    assert llm.client.api_key == "sk-from-settings"


def test_ask_without_a_key_is_a_message(store):
    result = _run("ask", "q")

    assert result.exit_code == 2
    assert "OPENAI_API_KEY" in result.output and "Answer" not in result.output
    assert isinstance(result.exception, SystemExit)


def test_the_server_does_not_start_without_a_key(store, monkeypatch):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: started.append(args))

    result = _run("serve")

    assert result.exit_code == 2
    assert "OPENAI_API_KEY" in result.output
    assert started == []


# ---- ragfuse search ---------------------------------------------------------------


def test_search_prints_the_passages_and_where_they_are(store):
    result = _run("search", "How long is the fan guaranteed?")

    assert result.exit_code == 0, result.output
    assert result.output == (
        "[1] boiler.pdf, page 2\n| Pump and fan | 5 years |\n\n[2] help.txt\nCall before 6 pm.\n"
    )


def test_search_as_json_has_the_spots(store):
    result = _run("search", "fan", "--json", "--k", "1")

    assert json.loads(result.output) == [
        {"source": "boiler.pdf", "page": 2, "spots": SPOTS, "text": "| Pump and fan | 5 years |"}
    ]


def test_search_takes_the_same_options_as_ask(store):
    result = _run("search", "fan", "--k", "3", "--filter", "page=2", "--no-rerank", "--alpha", "0.3")

    assert result.exit_code == 0, result.output
    assert store.searches[0]["k"] == 3
    assert store.searches[0]["filters"] == {"page": {"$eq": 2}}


def test_search_refuses_a_bad_filter(store):
    result = _run("search", "fan", "--filter-json", "not json")

    assert result.exit_code == 2
    assert "JSON" in result.output
    assert store.searches == []


@pytest.mark.parametrize("flags, printed", [([], "Nothing found.\n"), (["--json"], "[]\n")])
def test_search_that_finds_nothing_says_so(store, flags, printed):
    store.found = []

    result = _run("search", "fan", *flags)

    assert (result.exit_code, result.output) == (0, printed)


def test_search_shows_other_alphabets_in_json_as_they_are(store):
    store.found = [Document("साल", {"source": "a.txt"})]

    assert "साल" in _run("search", "fan", "--json").output


# ---- ragfuse read -----------------------------------------------------------------


def _docx(path):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_paragraph("Hello from Word")
    doc.save(str(path))
    return path


def test_read_file_gives_the_whole_text_of_each_type(tmp_path):
    text = tmp_path / "a.txt"
    text.write_text("Line one\n\nLine two é\n", encoding="utf-8")

    assert read_file(text) == "Line one\n\nLine two é\n"
    assert read_file(_docx(tmp_path / "a.docx")) == "Hello from Word"
    assert read_file(_pdf(tmp_path / "a.pdf", ["One", None, "Three"]), ocr=_FakeOCR()) == "One\nscanned page 1\nThree"
    image = tmp_path / "a.png"
    image.write_bytes(b"\x89PNG")
    assert read_file(image, ocr=_FakeOCR(image_text="From a photo")) == "From a photo"


def test_a_long_file_is_not_cut(tmp_path):
    long = " ".join(f"word{i}" for i in range(5000))
    path = tmp_path / "a.txt"
    path.write_text(long, encoding="utf-8")

    assert read_file(str(path)) == long


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx", "sheet.xlsx"])
def test_a_file_it_cannot_read_is_named(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"PK\x03\x04\xff\xfe not a real file")

    with pytest.raises(DocumentProcessingError, match=name):
        read_file(path)


def test_read_prints_the_text_and_nothing_else(store, tmp_path):
    (tmp_path / "a.txt").write_text("# Title\n\nWords\n", encoding="utf-8")

    result = _run("read", "a.txt")

    assert (result.exit_code, result.output) == (0, "# Title\n\nWords\n")


def test_read_ends_with_a_line_break(store, tmp_path):
    (tmp_path / "a.txt").write_text("Words", encoding="utf-8")

    assert _run("read", "a.txt").output == "Words\n"


def test_read_saves_to_a_file(store, tmp_path):
    (tmp_path / "a.txt").write_text("Größe\nWords", encoding="utf-8")

    result = _run("read", "a.txt", "--out", "b.md")

    assert (result.exit_code, result.output) == (0, "Saved b.md\n")
    assert (tmp_path / "b.md").read_text(encoding="utf-8") == "Größe\nWords\n"


def test_read_never_writes_over_the_file_it_reads(store, tmp_path):
    (tmp_path / "a.txt").write_text("Words", encoding="utf-8")

    result = _run("read", "a.txt", "--out", "./a.txt")

    assert result.exit_code == 2
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "Words"


def test_read_without_the_ocr_extra_names_the_install(store, tmp_path, monkeypatch):
    monkeypatch.setattr(processors, "default_ocr", lambda: None)
    (tmp_path / "a.png").write_bytes(b"\x89PNG")

    result = _run("read", "a.png")

    assert result.exit_code == 1
    assert "ragfuse-ai[ocr]" in result.output
    assert isinstance(result.exception, SystemExit)


def test_read_that_finds_no_text_fails(store, tmp_path, monkeypatch):
    monkeypatch.setattr(processors, "default_ocr", lambda: None)
    _pdf(tmp_path / "scan.pdf", [None])

    result = _run("read", "scan.pdf", "--out", "b.md")

    assert result.exit_code == 1
    assert "scan.pdf: no text found" in result.output
    assert not (tmp_path / "b.md").exists()


def test_read_needs_a_file_that_exists(store):
    result = _run("read", "missing.pdf")

    assert result.exit_code == 2
    assert "missing.pdf" in result.output


@needs_ocr
def test_read_reads_a_picture(store, tmp_path):
    _picture(tmp_path / "note.png", "PNG")

    result = _run("read", "note.png")

    assert result.exit_code == 0, result.output
    assert "Invoice 4127 for Dana Hughes" in result.output
