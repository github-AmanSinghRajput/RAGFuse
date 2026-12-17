# tests/test_cli.py
import pytest
from typer.testing import CliRunner

import ragfuse.cli as cli


class _FakePipeline:
    configs = []
    calls = []

    def __init__(self, cfg):
        _FakePipeline.configs.append(cfg)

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
    assert _FakePipeline.calls == [call]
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
