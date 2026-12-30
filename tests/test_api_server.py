import asyncio
import importlib
import os
import sys
import types
from types import SimpleNamespace

import pytest

from ragfuse.models import Document, RAGResponse


class _FakeFastAPI:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def get(self, *args, **kwargs):
        return self._decorator

    def post(self, *args, **kwargs):
        return self._decorator

    def exception_handler(self, *args, **kwargs):
        return self._decorator

    @staticmethod
    def _decorator(func):
        return func


class _FakeHTTPException(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _FakeJSONResponse:
    def __init__(self, content, status_code: int = 200):
        self.content = content
        self.status_code = status_code


class _FakeRequest:
    def __init__(self, host: str = "127.0.0.1", headers=None):
        self.client = SimpleNamespace(host=host)
        self.headers = headers or {}


class _FakeUploadFile:
    def __init__(self, filename: str, chunks):
        self.filename = filename
        self._chunks = list(chunks)

    async def read(self, size: int = -1):
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


_REPLACED_MODULES = ("fastapi", "fastapi.responses", "ragfuse.pipeline", "ragfuse.api.server", "uvicorn")


@pytest.fixture(autouse=True)
def _restore_real_modules():
    """These tests load the server against fake modules; put the real ones back after."""
    saved = {name: sys.modules.get(name) for name in _REPLACED_MODULES}
    yield
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def _load_server_module():
    fastapi_mod = types.ModuleType("fastapi")
    fastapi_mod.FastAPI = _FakeFastAPI
    fastapi_mod.UploadFile = object
    fastapi_mod.Form = lambda default=None, **kwargs: default
    fastapi_mod.Query = lambda default=None, **kwargs: default
    fastapi_mod.File = lambda default=None, **kwargs: default
    fastapi_mod.Header = lambda default=None, **kwargs: default
    fastapi_mod.Request = _FakeRequest
    fastapi_mod.HTTPException = _FakeHTTPException

    responses_mod = types.ModuleType("fastapi.responses")
    responses_mod.JSONResponse = _FakeJSONResponse
    responses_mod.StreamingResponse = object

    pipeline_mod = types.ModuleType("ragfuse.pipeline")

    class _BootstrapPipeline:
        def __init__(self, cfg):
            self.cfg = cfg

    pipeline_mod.RAGPipeline = _BootstrapPipeline

    sys.modules["fastapi"] = fastapi_mod
    sys.modules["fastapi.responses"] = responses_mod
    sys.modules["ragfuse.pipeline"] = pipeline_mod
    sys.modules.pop("ragfuse.api.server", None)

    return importlib.import_module("ragfuse.api.server")


def test_health_returns_status_and_version():
    server = _load_server_module()

    out = asyncio.run(server.health())

    assert out["status"] == "ok"
    assert out["version"]


def test_query_post_applies_overrides_and_filters(monkeypatch):
    server = _load_server_module()
    captured = {}

    def _fake_from_sources(cls, dict_config=None, yaml_path=None, env_prefix="RAGFUSE_"):
        captured["dict_config"] = dict_config
        return SimpleNamespace(
            api=SimpleNamespace(
                host="127.0.0.1",
                port=9000,
                auth_enabled=False,
                auth_token=None,
                rate_limit_enabled=False,
                rate_limit_requests=60,
                rate_limit_window_seconds=60,
            ),
            vector_store=SimpleNamespace(collection="demo", persist_directory="./db"),
        )

    class _FakePipeline:
        def __init__(self, cfg):
            self.cfg = cfg

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            captured["closed"] = True

        def ask(self, question, k=None, hybrid=False, alpha=None, filters=None, rerank=None):
            captured["ask"] = {
                "question": question,
                "k": k,
                "hybrid": hybrid,
                "alpha": alpha,
                "filters": filters,
                "cfg": self.cfg,
            }
            return RAGResponse(
                answer="stub-answer",
                sources=[Document(content="chunk", metadata={"source": "docs/sample.txt"})],
            )

    monkeypatch.setattr(server.RAGConfig, "from_sources", classmethod(_fake_from_sources))
    monkeypatch.setattr(server, "RAGPipeline", _FakePipeline)

    req = server.QueryRequest(
        question="What is RAGFuse?",
        top_k=4,
        collection="demo",
        persist_dir="./db",
        hybrid=True,
        filters={"source": "docs/sample.txt"},
    )
    out = asyncio.run(server.query_docs_post(req, request=_FakeRequest()))

    assert out == {
        "answer": "stub-answer",
        "sources": ["docs/sample.txt"],
        "passages": [{"source": "docs/sample.txt"}],
    }
    # "./db" is the directory the server is already configured with, so the
    # request is accepted without overriding it.
    assert captured["dict_config"] == {"vector_store": {"collection": "demo"}}
    assert captured["ask"]["question"] == "What is RAGFuse?"
    assert captured["ask"]["k"] == 4
    assert captured["ask"]["hybrid"] is True
    assert captured["ask"]["filters"] == {"source": {"$eq": "docs/sample.txt"}}
    assert captured["closed"] is True


def test_query_get_rejects_invalid_filter_json():
    server = _load_server_module()

    with pytest.raises(_FakeHTTPException) as exc:
        asyncio.run(server.query_docs_get(question="What is RAGFuse?", filters="{", request=_FakeRequest()))

    assert exc.value.status_code == 400
    assert exc.value.detail == "Invalid filters JSON."


def test_run_uses_uvicorn_with_config():
    server = _load_server_module()
    captured = {}

    uvicorn_mod = types.ModuleType("uvicorn")

    def _fake_run(app, host, port):
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port

    uvicorn_mod.run = _fake_run
    sys.modules["uvicorn"] = uvicorn_mod

    cfg = SimpleNamespace(api=SimpleNamespace(host="0.0.0.0", port=8123), llm=SimpleNamespace(provider="ollama"))
    server.run(cfg)

    assert captured["app"] is server.app
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 8123


def test_authorize_request_rejects_missing_token():
    server = _load_server_module()
    cfg = SimpleNamespace(
        api=SimpleNamespace(
            auth_enabled=True,
            auth_token="secret-token",
            rate_limit_enabled=False,
        )
    )

    with pytest.raises(_FakeHTTPException) as exc:
        server._authorize_request(
            cfg,
            endpoint="/query",
            request=_FakeRequest(),
            authorization=None,
            x_api_key=None,
        )

    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid or missing API token."


def test_authorize_request_enforces_rate_limit():
    server = _load_server_module()
    server._RATE_LIMIT_STATE.clear()
    cfg = SimpleNamespace(
        api=SimpleNamespace(
            auth_enabled=False,
            auth_token=None,
            rate_limit_enabled=True,
            rate_limit_requests=1,
            rate_limit_window_seconds=60,
        )
    )
    request = _FakeRequest(host="10.0.0.1")

    first = server._authorize_request(
        cfg,
        endpoint="/query",
        request=request,
        authorization=None,
        x_api_key=None,
    )
    assert first == "10.0.0.1"

    with pytest.raises(_FakeHTTPException) as exc:
        server._authorize_request(
            cfg,
            endpoint="/query",
            request=request,
            authorization=None,
            x_api_key=None,
        )

    assert exc.value.status_code == 429
    assert exc.value.detail == "Rate limit exceeded."


@pytest.fixture
def temps():
    """Temp files _persist_upload opened; closed and deleted like the /ingest endpoint does."""
    opened = []
    yield opened
    for tf in opened:
        tf.close()
        os.unlink(tf.name)


def test_persist_upload_rejects_oversized_file(temps):
    server = _load_server_module()
    cfg = SimpleNamespace(
        api=SimpleNamespace(
            allowed_upload_extensions=[".txt", ".pdf", ".docx"],
            max_upload_size_mb=1,
        )
    )
    upload = _FakeUploadFile("large.txt", [b"a" * (1024 * 1024 + 1)])

    with pytest.raises(_FakeHTTPException) as exc:
        asyncio.run(server._persist_upload(upload, cfg, temps=temps))

    assert exc.value.status_code == 413
    assert exc.value.detail == "Upload exceeds 1 MB limit."


def test_persist_upload_rejects_signature_mismatch(temps):
    server = _load_server_module()
    cfg = SimpleNamespace(
        api=SimpleNamespace(
            allowed_upload_extensions=[".txt", ".pdf", ".docx"],
            max_upload_size_mb=10,
        )
    )
    upload = _FakeUploadFile("bad.pdf", [b"not-a-pdf"])

    with pytest.raises(_FakeHTTPException) as exc:
        asyncio.run(server._persist_upload(upload, cfg, temps=temps))

    assert exc.value.status_code == 400
    assert exc.value.detail == "Uploaded file content does not match its extension."


def test_persist_upload_refuses_images_when_the_server_has_no_ocr(temps, monkeypatch):
    server = _load_server_module()
    monkeypatch.setattr(server, "ocr_available", lambda: False)
    cfg = SimpleNamespace(
        api=SimpleNamespace(allowed_upload_extensions=[".txt", ".png"], max_upload_size_mb=10)
    )
    upload = _FakeUploadFile("scan.png", [b"\x89PNG\r\n\x1a\n...."])

    with pytest.raises(_FakeHTTPException) as exc:
        asyncio.run(server._persist_upload(upload, cfg, temps=temps))

    assert exc.value.status_code == 400
    assert exc.value.detail == "Image uploads need OCR, which is not installed on this server."
    assert temps == []  # refused before anything was saved
