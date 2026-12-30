from fastapi import FastAPI, UploadFile, Form, Query, File, HTTPException, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from contextlib import closing
from typing import Any, Dict, Iterator, List, Optional, Tuple
import hmac
import ipaddress
import json
import logging
import re
import time
import zipfile

from ..config import RAGConfig
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from ..pipeline import RAGPipeline
from ..filters import FilterError, normalize
from ..models import CollectionNameError, DocumentProcessingError, RAGResponse, passage_place
from ..providers.registry import check_llm_key
from ..utils.ocr import IMAGE_SUFFIXES, ocr_available
from .. import __version__

app = FastAPI(title="RAGFuse API")
LOGGER = logging.getLogger("ragfuse.api")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


@app.exception_handler(CollectionNameError)
async def _collection_name_taken(request: Request, exc: CollectionNameError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


_RATE_LIMIT_STATE: Dict[str, List[float]] = {}
# Above this many tracked clients, clients idle for a full window are dropped.
_RATE_LIMIT_MAX_CLIENTS = 1024
_MAX_TOP_K = 50
# Collection names end up in Chroma collection, Pinecone index and Weaviate
# class names (and Weaviate GraphQL), so only a safe subset is accepted.
_COLLECTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}")
_UPLOAD_CHUNK_SIZE = 1024 * 1024
_RERANK_HELP = (
    "Search wider, then keep the passages that answer best, judged by a model on the server. "
    "Default: the server's RAGFUSE_RERANK_ENABLED."
)
_FILE_SIGNATURES: Dict[str, bytes] = {
    ".pdf": b"%PDF",
    ".docx": b"PK",
    ".pptx": b"PK",
    ".xlsx": b"PK",
    ".png": b"\x89PNG\r\n\x1a\n",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
}
# Office files are zip files. One made to fill the memory can be small until it is read.
_ZIP_SUFFIXES = {".docx", ".pptx", ".xlsx"}
_MAX_UNPACKED = 100  # times the upload limit


def _load_config():
    return RAGConfig.from_sources()


def _same_directory(requested: str, configured: Optional[str]) -> bool:
    """Compares the two paths as text, so a path a caller sent is never looked up on the server's disk."""
    if not configured:
        return False
    a, b = (os.path.abspath(os.path.expanduser(p)) for p in (requested, configured))
    return a == b


def _apply_overrides(
    base: RAGConfig,
    collection: Optional[str] = None,
    persist_dir: Optional[str] = None,
) -> RAGConfig:
    """
    Callers may pick a collection, but never a directory on the server. A
    `persist_dir` is accepted only when it names the directory the server is
    already configured with (older clients send it on every request).
    """
    if collection is not None and not _COLLECTION_NAME.fullmatch(collection):
        raise HTTPException(
            status_code=400,
            detail="Collection names may use letters, numbers, '-' and '_' (at most 63 characters).",
        )
    if persist_dir is not None and not _same_directory(
        persist_dir, base.vector_store.persist_directory
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "persist_dir must match the server's configured directory. "
                "Set RAGFUSE_VECTOR_STORE_PERSIST_DIRECTORY on the server to change it."
            ),
        )
    if not collection:
        return base
    return RAGConfig.from_sources(dict_config={"vector_store": {"collection": collection}})


def _load_config_with_overrides(
    collection: Optional[str] = None,
    persist_dir: Optional[str] = None,
) -> RAGConfig:
    return _apply_overrides(_load_config(), collection, persist_dir)


def _prepare_request(
    *,
    endpoint: str,
    request: Optional[Request],
    authorization: Optional[str],
    x_api_key: Optional[str],
    collection: Optional[str] = None,
    persist_dir: Optional[str] = None,
) -> Tuple[RAGConfig, str]:
    """Authorize against the server's own config first, then apply caller overrides."""
    base = _load_config()
    client_id = _authorize_request(
        base,
        endpoint=endpoint,
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    return _apply_overrides(base, collection, persist_dir), client_id


def _parse_filter_json(filters: Optional[str]) -> Optional[Dict[str, Any]]:
    if filters is None:
        return None

    try:
        parsed = json.loads(filters)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid filters JSON.") from exc

    if parsed is None:
        return None
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Filters must decode to a JSON object.")
    return parsed


def _log_event(level: str, event: str, **fields: Any) -> None:
    payload = {"event": event, **fields}
    getattr(LOGGER, level)(json.dumps(payload, sort_keys=True, default=str))


def _get_client_id(request: Optional[Request], trust_proxy_headers: bool = False) -> str:
    if request is None:
        return "unknown"

    # X-Forwarded-For is set by the caller unless a proxy rewrites it, so it is
    # only read when the server is configured to sit behind one. The proxy
    # appends the address it saw, so the last entry is the one to trust.
    if trust_proxy_headers:
        headers = getattr(request, "headers", {}) or {}
        forwarded = headers.get("x-forwarded-for")
        if forwarded:
            last = forwarded.split(",")[-1].strip()
            if last:
                return last

    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return host or "unknown"


def _extract_presented_token(
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> Optional[str]:
    if x_api_key:
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _enforce_auth(
    cfg: RAGConfig,
    *,
    endpoint: str,
    client_id: str,
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> None:
    if not cfg.api.auth_enabled:
        return

    presented = _extract_presented_token(authorization, x_api_key)
    expected = cfg.api.auth_token or ""
    # As bytes: compare_digest raises on non-ASCII text, which would turn a bad token into a 500.
    if not presented or not hmac.compare_digest(presented.encode(), expected.encode()):
        _log_event(
            "warning",
            "auth_failed",
            endpoint=endpoint,
            client_id=client_id,
        )
        raise HTTPException(status_code=401, detail="Invalid or missing API token.")


def _refuse_other_websites(cfg: RAGConfig, *, endpoint: str, client_id: str, request: Optional[Request]) -> None:
    """
    Without a token, any web page open in a browser on this computer could post a
    file to a server on localhost or spend its LLM credit. Browsers label such
    requests; programs such as curl and the Python clients don't send the label.
    """
    headers = getattr(request, "headers", None) or {}
    if cfg.api.auth_enabled or headers.get("sec-fetch-site") != "cross-site":
        return
    _log_event("warning", "cross_site_refused", endpoint=endpoint, client_id=client_id)
    raise HTTPException(
        status_code=403,
        detail="Requests from other websites need an API token. Set RAGFUSE_API_AUTH_ENABLED and RAGFUSE_API_AUTH_TOKEN.",
    )


def _enforce_rate_limit(
    cfg: RAGConfig,
    *,
    endpoint: str,
    client_id: str,
) -> None:
    if not cfg.api.rate_limit_enabled:
        return

    now = time.monotonic()
    window = cfg.api.rate_limit_window_seconds
    if len(_RATE_LIMIT_STATE) > _RATE_LIMIT_MAX_CLIENTS:
        idle = [
            key
            for key, stamps in _RATE_LIMIT_STATE.items()
            if not stamps or now - stamps[-1] >= window
        ]
        for key in idle:
            del _RATE_LIMIT_STATE[key]
    hits = _RATE_LIMIT_STATE.setdefault(client_id, [])
    hits[:] = [ts for ts in hits if now - ts < window]
    if len(hits) >= cfg.api.rate_limit_requests:
        _log_event(
            "warning",
            "rate_limited",
            endpoint=endpoint,
            client_id=client_id,
            window_seconds=window,
            max_requests=cfg.api.rate_limit_requests,
        )
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    hits.append(now)


def _authorize_request(
    cfg: RAGConfig,
    *,
    endpoint: str,
    request: Optional[Request],
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> str:
    client_id = _get_client_id(
        request, trust_proxy_headers=bool(getattr(cfg.api, "trust_proxy_headers", False))
    )
    # Rate limit first, so failed token guesses are throttled too.
    _enforce_rate_limit(cfg, endpoint=endpoint, client_id=client_id)
    _refuse_other_websites(cfg, endpoint=endpoint, client_id=client_id, request=request)
    _enforce_auth(
        cfg,
        endpoint=endpoint,
        client_id=client_id,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    return client_id


def _is_signature_valid(suffix: str, first_chunk: bytes) -> bool:
    expected = _FILE_SIGNATURES.get(suffix)
    if expected is None:
        return True
    return first_chunk.startswith(expected)


def _unpacked_size(path: str) -> int:
    """How large the parts of a Word, PowerPoint or Excel file are once unpacked."""
    try:
        with zipfile.ZipFile(path) as packed:
            return sum(part.file_size for part in packed.infolist())
    except zipfile.BadZipFile:
        return 0  # not a file that unpacks; reading it says so


async def _persist_upload(
    upload: UploadFile,
    cfg: RAGConfig,
    *,
    temps: List[NamedTemporaryFile],
) -> str:
    filename = upload.filename or ""
    suffix = Path(filename).suffix.lower()
    allowed_extensions = {ext.lower() for ext in cfg.api.allowed_upload_extensions}
    if not suffix or suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix or '[missing extension]'}.",
        )
    if suffix in IMAGE_SUFFIXES and not ocr_available():
        raise HTTPException(
            status_code=400,
            detail="Image uploads need OCR, which is not installed on this server.",
        )

    max_bytes = cfg.api.max_upload_size_mb * 1024 * 1024
    total_size = 0
    first_chunk = b""
    tf = NamedTemporaryFile(delete=False, suffix=suffix)
    temps.append(tf)

    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        if not first_chunk:
            first_chunk = chunk[:8]
        total_size += len(chunk)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {cfg.api.max_upload_size_mb} MB limit.",
            )
        tf.write(chunk)

    if total_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if not _is_signature_valid(suffix, first_chunk):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file content does not match its extension.",
        )

    tf.flush()
    if suffix in _ZIP_SUFFIXES and _unpacked_size(tf.name) > _MAX_UNPACKED * max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"This file unpacks to more than {_MAX_UNPACKED * cfg.api.max_upload_size_mb} MB.",
        )
    return tf.name


class DeleteRequest(BaseModel):
    ids: List[str]


class PurgeRequest(BaseModel):
    confirm: bool = False  # must be true


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(3, ge=1, le=_MAX_TOP_K)
    collection: Optional[str] = None
    persist_dir: Optional[str] = None
    hybrid: bool = Field(False, description="Hybrid search (keywords + meaning) at the default balance. Weaviate and pgvector; other stores ignore it.")
    alpha: Optional[float] = Field(None, ge=0.0, le=1.0, description="Hybrid balance, 0 = keywords only, 1 = meaning only. Giving it turns hybrid search on. Weaviate and pgvector; other stores ignore it.")
    filters: Optional[Dict[str, Any]] = None
    rerank: Optional[bool] = Field(None, description=_RERANK_HELP)


def _checked_filter(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    try:
        return normalize(filters)
    except FilterError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid filter: {exc}") from exc


def _answer_body(resp: RAGResponse) -> Dict[str, Any]:
    return {
        "answer": resp.answer,
        "sources": [s.metadata.get("source") for s in resp.sources],
        "passages": [passage_place(s.metadata) for s in resp.sources],
    }


def _run_query(
    cfg: RAGConfig,
    *,
    question: str,
    top_k: int,
    hybrid: bool,
    alpha: Optional[float],
    filters: Optional[Dict[str, Any]],
    rerank: Optional[bool],
) -> Dict[str, Any]:
    where = _checked_filter(filters)
    with RAGPipeline(cfg) as pipe:
        resp = pipe.ask(question, k=top_k, hybrid=hybrid, alpha=alpha, filters=where, rerank=rerank)
    return _answer_body(resp)


def _event(name: str, data: Dict[str, Any]) -> str:
    """One Server-Sent Event. JSON keeps line breaks in the text from ending it early."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


class _EventStream(StreamingResponse):
    """Closes its events when the response ends. If the client left halfway, that stops the LLM."""

    def __init__(self, events: Any) -> None:
        # The second header asks nginx not to hold the events back.
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        super().__init__(events, media_type="text/event-stream", headers=headers)
        self._events = events

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._events.close()


def _answer_events(items: Iterator[Any], **log: Any) -> Iterator[str]:
    """The items of `ask_stream` as events. The status was sent already, so an error is an event too."""
    with closing(items):
        try:
            for item in items:
                if isinstance(item, str):
                    yield _event("text", {"text": item})
                else:
                    body = _answer_body(item)
                    _log_event("info", "query_completed", sources=len(body["sources"]), **log)
                    yield _event("done", body)
        except Exception as exc:
            _log_event("error", "query_failed", error=f"{type(exc).__name__}: {exc}", **log)
            yield _event("error", {"detail": "The answer stopped because of an error on the server."})


@app.get("/health", summary="Health check")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/ingest", summary="Ingest documents into the knowledge base")
async def ingest_files(
    request: Request,
    files: List[UploadFile] = File(..., description="One or more PDF, Word, PowerPoint, Excel, web page, Markdown or text files, plus .png and .jpg if this server allows images"),
    collection: Optional[str] = Form(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Form(None, description="Must match the server's configured Chroma directory."),
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg, client_id = _prepare_request(
        endpoint="/ingest",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=collection,
        persist_dir=persist_dir,
    )

    paths: List[str] = []
    source_names: Dict[str, str] = {}
    temps: List[NamedTemporaryFile] = []
    try:
        if len(files) > cfg.api.max_upload_files:
            raise HTTPException(
                status_code=400,
                detail=f"Too many files. Limit is {cfg.api.max_upload_files}.",
            )
        for f in files:
            path = await _persist_upload(f, cfg, temps=temps)
            paths.append(path)
            # Record the uploaded name (never a client-supplied directory)
            # instead of the server's temporary path.
            source_names[path] = Path(f.filename or "").name or Path(path).name

        with RAGPipeline(cfg) as pipe:
            report = pipe.add_documents(paths, source_names=source_names)
        _log_event(
            "info",
            "ingest_completed",
            endpoint="/ingest",
            client_id=client_id,
            collection=cfg.vector_store.collection,
            files=len(paths),
            chunks_indexed=report.get("chunks_indexed"),
        )
        return report
    except DocumentProcessingError as exc:
        # Name the user's file. The error itself holds the server's temporary path.
        names = [name for path, name in source_names.items() if Path(path).name in str(exc)]
        raise HTTPException(
            status_code=400, detail=f"{names[0] if names else 'A file'} could not be read."
        ) from exc
    finally:
        for tf in temps:
            try:
                tf.close()
                os.unlink(tf.name)
            except Exception:
                pass



@app.get("/query", summary="Query the knowledge base")
async def query_docs_get(
    request: Request,
    question: str = Query(..., description="Your question in plain English."),
    top_k: int = Query(3, ge=1, le=_MAX_TOP_K, description="Number of top matching chunks to retrieve."),
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Must match the server's configured Chroma directory."),
    hybrid: bool = Query(False, description="Hybrid search (keywords + meaning) at the default balance. Weaviate and pgvector; other stores ignore it."),
    alpha: Optional[float] = Query(None, ge=0.0, le=1.0, description="Hybrid balance, 0 = keywords only, 1 = meaning only. Giving it turns hybrid search on. Weaviate and pgvector; other stores ignore it."),
    filters: Optional[str] = Query(None, description='JSON metadata filter, e.g. {"source": "docs/sample.txt"}'),
    rerank: Optional[bool] = Query(None, description=_RERANK_HELP),
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg, client_id = _prepare_request(
        endpoint="/query",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=collection,
        persist_dir=persist_dir,
    )
    out = _run_query(
        cfg,
        question=question,
        top_k=top_k,
        hybrid=hybrid,
        alpha=alpha,
        filters=_parse_filter_json(filters),
        rerank=rerank,
    )
    _log_event(
        "info",
        "query_completed",
        endpoint="/query",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        top_k=top_k,
        hybrid=hybrid or alpha is not None,
        alpha=alpha,
        sources=len(out["sources"]),
    )
    return out


@app.post("/query", summary="Query the knowledge base")
async def query_docs_post(
    req: QueryRequest,
    request: Request,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg, client_id = _prepare_request(
        endpoint="/query",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=req.collection,
        persist_dir=req.persist_dir,
    )
    out = _run_query(
        cfg,
        question=req.question,
        top_k=req.top_k,
        hybrid=req.hybrid,
        alpha=req.alpha,
        filters=req.filters,
        rerank=req.rerank,
    )
    _log_event(
        "info",
        "query_completed",
        endpoint="/query",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        top_k=req.top_k,
        hybrid=req.hybrid or req.alpha is not None,
        alpha=req.alpha,
        sources=len(out["sources"]),
    )
    return out


@app.post(
    "/query/stream",
    summary="Query the knowledge base and read the answer as it is written",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def query_docs_stream(
    req: QueryRequest,
    request: Request,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    """
    Server-Sent Events: `text` events with `{"text": "..."}` as the answer is written, then
    one `done` event with the same body as `/query`. If something fails after the answer
    began, an `error` event with `{"detail": "..."}` ends the stream instead.
    """
    cfg, client_id = _prepare_request(
        endpoint="/query/stream",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=req.collection,
        persist_dir=req.persist_dir,
    )
    where = _checked_filter(req.filters)
    # The search runs in ask_stream(), so the store can close before the answer is written.
    with RAGPipeline(cfg) as pipe:
        items = pipe.ask_stream(
            req.question, k=req.top_k, hybrid=req.hybrid, alpha=req.alpha, filters=where, rerank=req.rerank
        )
    events = _answer_events(
        items,
        endpoint="/query/stream",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        top_k=req.top_k,
        hybrid=req.hybrid or req.alpha is not None,
        alpha=req.alpha,
    )
    return _EventStream(events)


@app.post("/delete")
async def delete_items(
    req: DeleteRequest,
    request: Request,
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Must match the server's configured Chroma directory."),
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg, client_id = _prepare_request(
        endpoint="/delete",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=collection,
        persist_dir=persist_dir,
    )
    with RAGPipeline(cfg) as pipe:
        pipe.delete_by_ids(req.ids)
    _log_event(
        "info",
        "delete_completed",
        endpoint="/delete",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        deleted=len(req.ids),
    )
    return {"deleted": len(req.ids)}


@app.post("/purge")
async def purge(
    req: PurgeRequest,
    request: Request,
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Must match the server's configured Chroma directory."),
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg, client_id = _prepare_request(
        endpoint="/purge",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        collection=collection,
        persist_dir=persist_dir,
    )
    if not req.confirm:
        return JSONResponse({"error": "Set confirm=true to purge"}, status_code=400)
    with RAGPipeline(cfg) as pipe:
        pipe.purge_vector_store()
    _log_event(
        "info",
        "purge_completed",
        endpoint="/purge",
        client_id=client_id,
        collection=cfg.vector_store.collection,
    )
    return {"purged": True}


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run(config: Optional[RAGConfig] = None) -> None:
    import uvicorn

    cfg = config or _load_config()
    check_llm_key(cfg)
    host = cfg.api.host
    if not getattr(cfg.api, "auth_enabled", False) and not _is_loopback(host):
        _log_event(
            "warning",
            "api_exposed_without_auth",
            host=host,
            hint=(
                "Anyone who can reach this address can ingest, delete and purge. "
                "Set RAGFUSE_API_AUTH_ENABLED=true and RAGFUSE_API_AUTH_TOKEN, "
                "or listen on 127.0.0.1."
            ),
        )
    uvicorn.run(app, host=host, port=cfg.api.port)


if __name__ == "__main__":
    run()
