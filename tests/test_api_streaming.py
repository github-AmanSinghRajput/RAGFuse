# tests/test_api_streaming.py
"""POST /query/stream and the `rerank` field, through the real FastAPI app."""
import http.client
import json
import threading
import time

import pytest

pytest.importorskip("fastapi")

from ragfuse.models import Document, LLMError, RAGResponse, VectorStoreError
from tests.test_api_security import _client, server  # noqa: F401 (a fixture)

RESPONSE = RAGResponse(answer='Paris,\n"yes".', sources=[Document("chunk", {"source": "a.txt"})])


class _Pipeline:
    asked = []
    log = []

    def __init__(self, cfg):
        self.cfg = cfg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.log.append("store closed")

    def ask(self, question, **kwargs):
        self.asked.append(kwargs)
        return RESPONSE

    def ask_stream(self, question, **kwargs):
        self.asked.append(kwargs)
        self.log.append("searched")
        return self.answer()

    def answer(self):
        self.log.append("answering")
        yield "Paris,\n"
        yield '"yes".'
        yield RESPONSE


@pytest.fixture
def api(server, monkeypatch):  # noqa: F811
    _Pipeline.asked, _Pipeline.log = [], []
    monkeypatch.setattr(server, "RAGPipeline", _Pipeline)
    return server


def _events(text):
    events = []
    for block in text.split("\n\n")[:-1]:
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_the_stream_is_text_events_then_the_same_body_as_query(api):
    resp = _client(api).post("/query/stream", json={"question": "q"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert _events(resp.text) == [
        ("text", {"text": "Paris,\n"}),
        ("text", {"text": '"yes".'}),
        ("done", _client(api).post("/query", json={"question": "q"}).json()),
    ]


def test_the_store_is_closed_before_the_answer_is_written(api):
    _client(api).post("/query/stream", json={"question": "q"})

    assert _Pipeline.log == ["searched", "store closed", "answering"]


def test_every_field_reaches_the_pipeline(api):
    body = {"question": "q", "top_k": 7, "hybrid": True, "alpha": 0.3, "filters": {"n": 1}, "rerank": True}

    _client(api).post("/query/stream", json=body)
    _client(api).post("/query", json=body)

    (streamed, asked) = _Pipeline.asked
    assert streamed == asked
    assert (asked["k"], asked["hybrid"], asked["alpha"], asked["rerank"]) == (7, True, 0.3, True)


@pytest.mark.parametrize("query, expected", [("", None), ("&rerank=true", True), ("&rerank=false", False)])
def test_get_query_takes_rerank(api, query, expected):
    _client(api).get("/query?question=q" + query)

    assert _Pipeline.asked[0]["rerank"] is expected


def test_an_error_halfway_is_an_event_and_its_details_stay_in_the_log(api, monkeypatch):
    logged = []
    monkeypatch.setattr(api, "_log_event", lambda level, event, **fields: logged.append((level, event, fields)))

    def answer(self):
        yield "Paris"
        raise LLMError("Incorrect API key provided: sk-abc")

    monkeypatch.setattr(_Pipeline, "answer", answer)

    resp = _client(api).post("/query/stream", json={"question": "q"})

    text, error = _events(resp.text)
    assert text == ("text", {"text": "Paris"})
    assert error == ("error", {"detail": "The answer stopped because of an error on the server."})
    assert "sk-abc" not in resp.text
    ((level, event, fields),) = logged
    assert (level, event) == ("error", "query_failed") and "Incorrect API key" in fields["error"]


# ---- the same checks as /query, before anything is searched ----------------------------

@pytest.mark.parametrize(
    "body, status",
    [
        ({"question": "q", "filters": {"a": {"$regex": "x"}}}, 400),
        ({"question": "q", "collection": "../up"}, 400),
        ({"question": "q", "persist_dir": "/"}, 400),
        ({"question": "q", "top_k": 51}, 422),
        ({"question": "q", "alpha": 2}, 422),
        ({}, 422),
    ],
    ids=str,
)
def test_a_wrong_request_gets_a_status_not_a_stream(api, body, status):
    assert _client(api).post("/query/stream", json=body).status_code == status
    assert _Pipeline.asked == []


def test_a_failed_search_gets_a_status_not_a_stream(api, monkeypatch):
    from fastapi.testclient import TestClient

    def ask_stream(self, question, **kwargs):
        raise VectorStoreError("database is down")

    monkeypatch.setattr(_Pipeline, "ask_stream", ask_stream)

    resp = TestClient(api.app, raise_server_exceptions=False).post("/query/stream", json={"question": "q"})

    assert resp.status_code == 500


def test_the_stream_needs_the_token(api, monkeypatch):
    monkeypatch.setenv("RAGFUSE_API_AUTH_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_AUTH_TOKEN", "s3cret")

    assert _client(api).post("/query/stream", json={"question": "q"}).status_code == 401
    allowed = _client(api).post("/query/stream", json={"question": "q"}, headers={"X-API-Key": "s3cret"})
    assert allowed.status_code == 200


def test_the_stream_refuses_other_websites(api):
    resp = _client(api).post("/query/stream", json={"question": "q"}, headers={"Sec-Fetch-Site": "cross-site"})

    assert resp.status_code == 403
    assert _Pipeline.asked == []


def test_the_stream_counts_toward_the_rate_limit(api, monkeypatch):
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RAGFUSE_API_RATE_LIMIT_REQUESTS", "1")

    assert _client(api).post("/query", json={"question": "q"}).status_code == 200
    assert _client(api).post("/query/stream", json={"question": "q"}).status_code == 429


# ---- over a real connection: the test client above waits for the whole body -----------------

@pytest.fixture
def running(api):
    uvicorn = pytest.importorskip("uvicorn")
    srv = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    until = time.monotonic() + 10
    while not srv.started and time.monotonic() < until:
        time.sleep(0.01)
    yield srv.servers[0].sockets[0].getsockname()[1]
    srv.should_exit = True
    thread.join(10)


def _ask(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/query/stream", json.dumps({"question": "q"}), {"content-type": "application/json"})
    return conn, conn.getresponse()


def test_each_piece_is_sent_as_it_is_written(running, monkeypatch):
    first_read = threading.Event()
    waited_in_vain = []

    def answer(self):
        yield "Paris"
        waited_in_vain.append(not first_read.wait(5))
        yield RESPONSE

    monkeypatch.setattr(_Pipeline, "answer", answer)

    conn, resp = _ask(running)
    assert resp.readline() + resp.readline() == b'event: text\ndata: {"text": "Paris"}\n'
    first_read.set()
    rest = resp.read().decode()
    conn.close()

    assert waited_in_vain == [False]
    assert _events(rest.lstrip("\n"))[0][0] == "done"


def test_a_client_that_leaves_stops_the_llm(running, monkeypatch):
    stopped = threading.Event()

    def answer(self):
        until = time.monotonic() + 8
        try:
            while time.monotonic() < until:
                yield "more "
                time.sleep(0.01)
            yield RESPONSE
        except GeneratorExit:
            stopped.set()
            raise

    monkeypatch.setattr(_Pipeline, "answer", answer)

    conn, resp = _ask(running)
    resp.readline()
    resp.close()
    conn.close()

    assert stopped.wait(4), "the LLM kept writing to nobody"
