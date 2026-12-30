# tests/test_api_security.py
"""Security behaviour of the REST API, exercised through the real FastAPI app."""
import importlib
import sys

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from ragfuse.models import Document, RAGResponse


class _FakePipeline:
    created = []
    asked = []
    closed = 0

    def __init__(self, cfg):
        self.cfg = cfg
        _FakePipeline.created.append(cfg)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _FakePipeline.closed += 1

    def ask(self, question, k=None, hybrid=False, alpha=None, filters=None, rerank=None):
        _FakePipeline.asked.append({"hybrid": hybrid, "alpha": alpha})
        return RAGResponse(answer="ok", sources=[Document("chunk", {"source": "a.txt"})])


@pytest.fixture
def server(monkeypatch, tmp_path):
    for name in list(__import__("os").environ):
        if name.startswith("RAGFUSE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY", str(tmp_path / "db"))

    monkeypatch.delitem(sys.modules, "ragfuse.api.server", raising=False)
    module = importlib.import_module("ragfuse.api.server")
    monkeypatch.setattr(module, "RAGPipeline", _FakePipeline)
    module._RATE_LIMIT_STATE.clear()
    _FakePipeline.created.clear()
    _FakePipeline.asked.clear()
    _FakePipeline.closed = 0
    return module


def _client(server):
    return fastapi_testclient.TestClient(server.app)


def test_query_rejects_a_persist_dir_the_server_was_not_configured_with(server, tmp_path):
    resp = _client(server).post(
        "/query", json={"question": "q", "persist_dir": str(tmp_path / "somewhere-else")}
    )

    assert resp.status_code == 400
    assert _FakePipeline.created == []


def test_query_accepts_the_configured_persist_dir(server, tmp_path):
    resp = _client(server).post(
        "/query", json={"question": "q", "persist_dir": str(tmp_path / "db")}
    )

    assert resp.status_code == 200
    assert resp.json() == {"answer": "ok", "sources": ["a.txt"], "passages": [{"source": "a.txt"}]}


def test_ingest_rejects_a_foreign_persist_dir_before_reading_uploads(server, tmp_path):
    resp = _client(server).post(
        "/ingest",
        files={"files": ("a.txt", b"hello", "text/plain")},
        data={"persist_dir": "/"},
    )

    assert resp.status_code == 400
    assert _FakePipeline.created == []


@pytest.mark.parametrize("name", ["bad{Get}", "../up", "a b", "x" * 64, ""])
def test_query_rejects_unsafe_collection_names(server, name):
    resp = _client(server).post("/query", json={"question": "q", "collection": name})

    assert resp.status_code == 400
    assert _FakePipeline.created == []


@pytest.mark.parametrize("top_k", [0, 51])
def test_query_rejects_top_k_out_of_range(server, top_k):
    client = _client(server)

    assert client.post("/query", json={"question": "q", "top_k": top_k}).status_code == 422
    assert client.get("/query", params={"question": "q", "top_k": top_k}).status_code == 422


def test_forwarded_for_header_is_ignored_by_default(server, monkeypatch):
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_REQUESTS", "1")
    client = _client(server)

    first = client.post("/query", json={"question": "q"}, headers={"X-Forwarded-For": "1.1.1.1"})
    second = client.post("/query", json={"question": "q"}, headers={"X-Forwarded-For": "2.2.2.2"})

    assert first.status_code == 200
    assert second.status_code == 429


def test_forwarded_for_header_is_used_behind_a_trusted_proxy(server, monkeypatch):
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("RAGFUSE_API_TRUST_PROXY_HEADERS", "true")
    client = _client(server)

    # The proxy appends the address it saw, so only the last entry counts.
    first = client.post("/query", json={"question": "q"}, headers={"X-Forwarded-For": "9.9.9.9, 1.1.1.1"})
    second = client.post("/query", json={"question": "q"}, headers={"X-Forwarded-For": "8.8.8.8, 1.1.1.1"})
    other = client.post("/query", json={"question": "q"}, headers={"X-Forwarded-For": "2.2.2.2"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert other.status_code == 200


def test_rate_limit_state_forgets_idle_clients(server):
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        api=SimpleNamespace(rate_limit_enabled=True, rate_limit_requests=5, rate_limit_window_seconds=60)
    )
    for i in range(5000):
        server._RATE_LIMIT_STATE[f"10.0.{i // 256}.{i % 256}"] = [-1_000_000.0]

    server._enforce_rate_limit(cfg, endpoint="/query", client_id="10.9.9.9")

    assert len(server._RATE_LIMIT_STATE) == 1


def test_run_warns_when_listening_on_the_network_without_auth(server, monkeypatch):
    from types import ModuleType, SimpleNamespace

    events = []
    monkeypatch.setattr(server, "_log_event", lambda level, event, **f: events.append((level, event)))
    fake_uvicorn = ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, host, port: None
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)

    server.run(SimpleNamespace(api=SimpleNamespace(host="0.0.0.0", port=8000, auth_enabled=False)))
    server.run(SimpleNamespace(api=SimpleNamespace(host="127.0.0.1", port=8000, auth_enabled=False)))

    assert events == [("warning", "api_exposed_without_auth")]


def test_ingest_records_the_uploaded_file_name_not_the_temp_path(server, monkeypatch):
    captured = {}

    class _IngestPipeline(_FakePipeline):
        def add_documents(self, paths, source_names=None):
            captured["names"] = sorted((source_names or {}).values())
            return {"documents_ingested": len(paths), "chunks_indexed": 1}

    monkeypatch.setattr(server, "RAGPipeline", _IngestPipeline)

    resp = _client(server).post(
        "/ingest",
        files=[
            ("files", ("q3-report.txt", b"hello", "text/plain")),
            ("files", ("notes.txt", b"world", "text/plain")),
        ],
    )

    assert resp.status_code == 200
    assert captured["names"] == ["notes.txt", "q3-report.txt"]


def test_failed_token_guesses_count_toward_the_rate_limit(server, monkeypatch):
    monkeypatch.setenv("RAGFUSE_API_AUTH_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_AUTH_TOKEN", "the-real-token")
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_REQUESTS", "2")
    client = _client(server)

    guesses = [
        client.post("/query", json={"question": "q"}, headers={"X-API-Key": f"guess-{i}"}).status_code
        for i in range(3)
    ]

    assert guesses == [401, 401, 429]


def test_bad_filter_returns_400(server):
    client = _client(server)

    post = client.post("/query", json={"question": "q", "filters": {"a": {"$regex": "x"}}})
    get = client.get("/query", params={"question": "q", "filters": '{"a": {"$regex": "x"}}'})

    assert post.status_code == 400 and "$regex" in post.json()["detail"]
    assert get.status_code == 400 and "$regex" in get.json()["detail"]
    assert _FakePipeline.created == []


def test_alpha_validated_422(server):
    client = _client(server)

    post = client.post("/query", json={"question": "q", "alpha": 1.5})
    get = client.get("/query", params={"question": "q", "alpha": -0.1})

    assert (post.status_code, get.status_code) == (422, 422)
    assert _FakePipeline.created == []


def test_alpha_reaches_pipeline_and_pipeline_is_closed(server):
    client = _client(server)

    post = client.post("/query", json={"question": "q", "alpha": 0.25})
    get = client.get("/query", params={"question": "q", "alpha": 0.75})

    assert (post.status_code, get.status_code) == (200, 200)
    assert _FakePipeline.asked == [
        {"hybrid": False, "alpha": 0.25},
        {"hybrid": False, "alpha": 0.75},
    ]
    assert _FakePipeline.closed == 2


def test_a_folder_from_a_caller_is_never_looked_up_on_disk(server, tmp_path):
    # A link to the configured folder is another path. Following it would tell callers what exists.
    (tmp_path / "db").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "db")

    linked = _client(server).post("/query", json={"question": "q", "persist_dir": str(tmp_path / "link")})
    spelled = _client(server).post("/query", json={"question": "q", "persist_dir": str(tmp_path / "x" / ".." / "db")})

    assert (linked.status_code, spelled.status_code) == (400, 200)


@pytest.fixture
def with_token(monkeypatch, server):
    monkeypatch.setenv("RAGFUSE_API_AUTH_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_AUTH_TOKEN", "right-token")
    return server


def test_a_token_with_odd_characters_is_refused_not_a_server_error(with_token):
    resp = _client(with_token).post("/query", json={"question": "q"}, headers={"X-API-Key": "tök€n".encode()})

    assert resp.status_code == 401


def test_another_website_cannot_use_a_server_without_a_token(server):
    client = _client(server)
    elsewhere = {"Sec-Fetch-Site": "cross-site"}

    answers = [
        client.post("/ingest", files={"files": ("a.txt", b"planted", "text/plain")}, headers=elsewhere),
        client.post("/query", json={"question": "q"}, headers=elsewhere),
        client.get("/query", params={"question": "q"}, headers=elsewhere),
        client.request("DELETE", "/documents", json={"ids": ["x"]}, headers=elsewhere),
        client.post("/purge", json={"confirm": True}, headers=elsewhere),
    ]

    assert [r.status_code for r in answers][:3] == [403, 403, 403]
    assert all(r.status_code in (403, 404, 405) for r in answers)
    assert _FakePipeline.created == []


@pytest.mark.parametrize("site", ["same-origin", "same-site", "none"])
def test_the_api_page_and_local_apps_still_work_without_a_token(server, site):
    resp = _client(server).post("/query", json={"question": "q"}, headers={"Sec-Fetch-Site": site})

    assert resp.status_code == 200


def test_another_website_with_the_token_is_let_in(with_token):
    resp = _client(with_token).post(
        "/query", json={"question": "q"}, headers={"Sec-Fetch-Site": "cross-site", "X-API-Key": "right-token"}
    )

    assert resp.status_code == 200


def test_a_collection_name_that_is_taken_is_a_400(server, monkeypatch):
    from ragfuse.models import CollectionNameError

    def refuse(cfg):
        raise CollectionNameError("already holds 'team-a'")

    monkeypatch.setattr(server, "RAGPipeline", refuse)

    resp = _client(server).post("/query", json={"question": "q", "collection": "team_a"})

    assert (resp.status_code, resp.json()) == (400, {"detail": "already holds 'team-a'"})
