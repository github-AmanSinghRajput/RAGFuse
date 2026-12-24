# tests/test_cli.py
import pytest
from typer.testing import CliRunner

import ragfuse.cli as cli


class _FakePipeline:
    configs = []
    calls = []

    def __init__(self, cfg):
        _FakePipeline.configs.append(cfg)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _FakePipeline.calls.append(("closed",))

    def ask_stream(self, question, **kwargs):
        from ragfuse.models import Document, RAGResponse

        _FakePipeline.calls.append(("ask", question, kwargs))
        return iter(["It is", " ok.", RAGResponse(answer="It is ok.", sources=[Document("d", {"source": "a.txt"})])])

    def delete_by_ids(self, ids):
        _FakePipeline.calls.append(("delete", ids))

    def purge_vector_store(self):
        _FakePipeline.calls.append(("purge",))


@pytest.fixture(autouse=True)
def _fake_pipeline(monkeypatch):
    _FakePipeline.configs.clear()
    _FakePipeline.calls.clear()
    monkeypatch.setattr(cli, "RAGPipeline", _FakePipeline)


@pytest.mark.parametrize(
    "args,call",
    [
        (["delete", "id-1", "--collection", "c1", "--persist-dir", "./db"], ("delete", ["id-1"])),
        (["purge", "--yes", "--collection", "c1", "--persist-dir", "./db"], ("purge",)),
    ],
)
def test_delete_and_purge_accept_persist_dir(args, call):
    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    assert _FakePipeline.calls == [call, ("closed",)]
    assert _FakePipeline.configs[0].vector_store.persist_directory == "./db"
    assert _FakePipeline.configs[0].vector_store.collection == "c1"


def test_purge_refuses_without_yes():
    result = CliRunner().invoke(cli.app, ["purge"])

    assert result.exit_code == 1
    assert _FakePipeline.calls == []


def _all_output(result):
    text = result.output
    try:
        text += result.stderr
    except (ValueError, AttributeError):
        pass
    return text


@pytest.mark.parametrize(
    "args, mentions",
    [
        (["ask", "q", "--filter-json", '{"a": {"$regex": "x"}}'], "$regex"),
        (["ask", "q", "--filter-json", "not json"], "JSON"),
        (["ask", "q", "--filter-json", '["a"]'], "JSON object"),
    ],
)
def test_bad_filter_exits_2_with_message(args, mentions):
    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 2, _all_output(result)
    assert mentions in _all_output(result)
    assert _FakePipeline.configs == []  # rejected before loading any model


def test_alpha_option_turns_on_hybrid():
    result = CliRunner().invoke(cli.app, ["ask", "q", "--alpha", "0.3"])

    assert result.exit_code == 0, _all_output(result)
    name, question, kwargs = _FakePipeline.calls[0]
    assert (name, question, kwargs["alpha"]) == ("ask", "q", 0.3)
    assert _FakePipeline.calls[-1] == ("closed",)


def test_hybrid_flag_alone_passes_no_alpha():
    result = CliRunner().invoke(cli.app, ["ask", "q", "--hybrid"])

    assert result.exit_code == 0, _all_output(result)
    _, _, kwargs = _FakePipeline.calls[0]
    assert kwargs["hybrid"] is True and kwargs["alpha"] is None


@pytest.mark.parametrize("flags, expected", [([], None), (["--rerank"], True), (["--no-rerank"], False)])
def test_rerank_flag_overrides_the_setting_only_when_given(flags, expected):
    result = CliRunner().invoke(cli.app, ["ask", "q", *flags])

    assert result.exit_code == 0, _all_output(result)
    assert _FakePipeline.calls[0][2]["rerank"] is expected


def test_the_answer_prints_as_it_arrives_and_reads_like_before(monkeypatch):
    printed = []
    echo = cli.typer.echo
    monkeypatch.setattr(cli.typer, "echo", lambda message="", **kw: printed.append(message) or echo(message, **kw))

    result = CliRunner().invoke(cli.app, ["ask", "q"])

    assert result.output == "\nAnswer:\nIt is ok.\n\nSources:\n  [1] a.txt\n"
    assert "It is" in printed and " ok." in printed


@pytest.mark.parametrize("after", [0, 1])
def test_an_llm_error_is_a_message_not_a_traceback(monkeypatch, after):
    from ragfuse.models import LLMError

    def ask_stream(self, question, **kwargs):
        yield from ["It is"][:after]
        raise LLMError("the key was refused")

    monkeypatch.setattr(_FakePipeline, "ask_stream", ask_stream)

    result = CliRunner().invoke(cli.app, ["ask", "q"])

    assert result.exit_code == 1
    assert "the key was refused" in _all_output(result)
    assert isinstance(result.exception, SystemExit)
    assert "Sources" not in result.output
    assert _FakePipeline.calls == [("closed",)]


@pytest.mark.parametrize("value", ["2", "-0.5"])
def test_alpha_option_rejects_out_of_range(value):
    result = CliRunner().invoke(cli.app, ["ask", "q", "--alpha", value])

    assert result.exit_code != 0
    assert _FakePipeline.configs == []


def test_ingest_explains_an_unreadable_file_without_a_traceback(monkeypatch):
    from ragfuse.models import DocumentProcessingError

    def add_documents(self, paths):
        raise DocumentProcessingError('note.png: reading images needs OCR. Install it with: pip install "ragfuse-ai[ocr]"')

    monkeypatch.setattr(_FakePipeline, "add_documents", add_documents, raising=False)

    result = CliRunner().invoke(cli.app, ["ingest", "note.png"])

    assert result.exit_code == 1
    assert 'note.png: reading images needs OCR. Install it with: pip install "ragfuse-ai[ocr]"' in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("error", ["ConfigurationError", "VectorStoreError"])
@pytest.mark.parametrize("args", [["ask", "q"], ["ingest", "a.txt"], ["delete", "id-1"], ["purge", "--yes"]])
def test_a_setting_that_cannot_work_is_a_message_not_a_traceback(monkeypatch, args, error):
    from ragfuse import models

    def refuse(cfg):
        raise getattr(models, error)("RAGFUSE_VECTOR_STORE_PGVECTOR_URL is missing")

    monkeypatch.setattr(cli, "RAGPipeline", refuse)

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 2
    assert "RAGFUSE_VECTOR_STORE_PGVECTOR_URL is missing" in _all_output(result)
    assert "Traceback" not in _all_output(result)


def test_tracebacks_never_show_local_variables():
    # They hold API keys and database passwords.
    assert cli.app.pretty_exceptions_show_locals is False


COMMANDS = [["ask", "q"], ["ingest", "a.txt"], ["delete", "id-1"], ["purge", "--yes"], ["serve"]]


@pytest.mark.parametrize("args", COMMANDS)
def test_a_missing_api_key_is_a_message_not_a_traceback(monkeypatch, tmp_path, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAGFUSE_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 2
    assert "OPENAI_API_KEY" in result.output
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("args", COMMANDS)
def test_a_mistyped_setting_names_the_setting_and_never_the_keys(monkeypatch, tmp_path, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_PROVIDER", "postgress")

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 2
    assert "vector_store.provider" in result.output and "pgvector" in result.output
    assert "sk-secret-value" not in result.output
    assert isinstance(result.exception, SystemExit)


def test_a_config_file_that_does_not_exist_is_a_message(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(cli.app, ["ask", "q", "--config", "missing.yaml"])

    assert result.exit_code == 2
    assert "missing.yaml" in result.output
    assert isinstance(result.exception, SystemExit)


NUMBERS = {
    "EMBEDDINGS_BATCH_SIZE": "embeddings.batch_size",
    "VECTOR_STORE_WEAVIATE_GRPC_PORT": "vector_store.weaviate_grpc_port",
    "VECTOR_STORE_WEAVIATE_HYBRID_ALPHA": "vector_store.weaviate_hybrid_alpha",
    "VECTOR_STORE_HYBRID_ALPHA": "vector_store.hybrid_alpha",
    "LLM_TEMPERATURE": "llm.temperature",
    "LLM_MAX_TOKENS": "llm.max_tokens",
    "PROCESSING_CHUNK_SIZE": "processing.chunk_size",
    "PROCESSING_CHUNK_OVERLAP": "processing.chunk_overlap",
    "PROCESSING_MAX_DOCUMENTS_PER_QUERY": "processing.max_documents_per_query",
    "API_PORT": "api.port",
    "API_RATE_LIMIT_REQUESTS": "api.rate_limit_requests",
    "API_RATE_LIMIT_WINDOW_SECONDS": "api.rate_limit_window_seconds",
    "API_MAX_UPLOAD_SIZE_MB": "api.max_upload_size_mb",
    "API_MAX_UPLOAD_FILES": "api.max_upload_files",
}


@pytest.mark.parametrize("variable, setting", NUMBERS.items())
def test_a_number_that_is_not_one_names_the_setting(monkeypatch, tmp_path, variable, setting):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv(f"RAGFUSE_{variable}", "many")

    result = CliRunner().invoke(cli.app, ["ask", "q"])

    assert result.exit_code == 2
    assert setting in result.output and "valid" in result.output
    assert isinstance(result.exception, SystemExit)
