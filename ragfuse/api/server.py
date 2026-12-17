from fastapi import FastAPI, UploadFile, Form, Query, File, HTTPException, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import hmac
import json
import logging
import time

from ..config import RAGConfig
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from ..pipeline import RAGPipeline
from .. import __version__

app = FastAPI(title="RAGFuse API")
LOGGER = logging.getLogger("ragfuse.api")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False

_RATE_LIMIT_STATE: Dict[str, List[float]] = {}
_UPLOAD_CHUNK_SIZE = 1024 * 1024
_FILE_SIGNATURES: Dict[str, bytes] = {
    ".pdf": b"%PDF",
    ".docx": b"PK",
}


def _load_config():
    return RAGConfig.from_sources()


def _load_config_with_overrides(
    collection: Optional[str] = None,
    persist_dir: Optional[str] = None,
) -> RAGConfig:
    if not collection and not persist_dir:
        return _load_config()

    overrides: Dict[str, Any] = {"vector_store": {}}
    if collection:
        overrides["vector_store"]["collection"] = collection
    if persist_dir:
        overrides["vector_store"]["persist_directory"] = persist_dir
    return RAGConfig.from_sources(dict_config=overrides)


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


def _get_client_id(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"

    headers = getattr(request, "headers", {}) or {}
    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()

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
    if not presented or not hmac.compare_digest(presented, expected):
        _log_event(
            "warning",
            "auth_failed",
            endpoint=endpoint,
            client_id=client_id,
        )
        raise HTTPException(status_code=401, detail="Invalid or missing API token.")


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
    client_id = _get_client_id(request)
    _enforce_auth(
        cfg,
        endpoint=endpoint,
        client_id=client_id,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    _enforce_rate_limit(cfg, endpoint=endpoint, client_id=client_id)
    return client_id


def _is_signature_valid(suffix: str, first_chunk: bytes) -> bool:
    expected = _FILE_SIGNATURES.get(suffix)
    if expected is None:
        return True
    return first_chunk.startswith(expected)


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
    return tf.name


class DeleteRequest(BaseModel):
    ids: List[str]


class PurgeRequest(BaseModel):
    confirm: bool = False  # must be true


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    collection: Optional[str] = None
    persist_dir: Optional[str] = None
    hybrid: bool = False
    filters: Optional[Dict[str, Any]] = None


def _run_query(
    *,
    question: str,
    top_k: int,
    collection: Optional[str],
    persist_dir: Optional[str],
    hybrid: bool,
    filters: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    cfg = _load_config_with_overrides(collection=collection, persist_dir=persist_dir)
    pipe = RAGPipeline(cfg)
    resp = pipe.ask(question, k=top_k, hybrid=hybrid, filters=filters)
    return {
        "answer": resp.answer,
        "sources": [s.metadata.get("source") for s in resp.sources],
    }


@app.get("/health", summary="Health check")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/ingest", summary="Ingest documents into the knowledge base")
async def ingest_files(
    files: List[UploadFile] = File(..., description="One or more .txt or .pdf files"),
    collection: Optional[str] = Form(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Form(None, description="Optional Chroma persist directory (for local dev)."),
    request: Optional[Request] = None,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg = _load_config_with_overrides(collection=collection, persist_dir=persist_dir)
    client_id = _authorize_request(
        cfg,
        endpoint="/ingest",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    pipe = RAGPipeline(cfg)

    paths: List[str] = []
    temps: List[NamedTemporaryFile] = []
    try:
        if len(files) > cfg.api.max_upload_files:
            raise HTTPException(
                status_code=400,
                detail=f"Too many files. Limit is {cfg.api.max_upload_files}.",
            )
        for f in files:
            paths.append(await _persist_upload(f, cfg, temps=temps))

        report = pipe.add_documents(paths)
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
    finally:
        for tf in temps:
            try:
                tf.close()
                os.unlink(tf.name)
            except Exception:
                pass



@app.get("/query", summary="Query the knowledge base")
async def query_docs_get(
    question: str = Query(..., description="Your question in plain English."),
    top_k: int = Query(3, description="Number of top matching chunks to retrieve."),
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory (for local dev)."),
    hybrid: bool = Query(
        False, description="Use hybrid search when supported (e.g., Weaviate)."
    ),
    filters: Optional[str] = Query(None, description='JSON metadata filter, e.g. {"source": "docs/sample.txt"}'),
    request: Optional[Request] = None,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg = _load_config_with_overrides(collection=collection, persist_dir=persist_dir)
    client_id = _authorize_request(
        cfg,
        endpoint="/query",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    out = _run_query(
        question=question,
        top_k=top_k,
        collection=collection,
        persist_dir=persist_dir,
        hybrid=hybrid,
        filters=_parse_filter_json(filters),
    )
    _log_event(
        "info",
        "query_completed",
        endpoint="/query",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        top_k=top_k,
        hybrid=hybrid,
        sources=len(out["sources"]),
    )
    return out


@app.post("/query", summary="Query the knowledge base")
async def query_docs_post(
    req: QueryRequest,
    request: Optional[Request] = None,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg = _load_config_with_overrides(collection=req.collection, persist_dir=req.persist_dir)
    client_id = _authorize_request(
        cfg,
        endpoint="/query",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    out = _run_query(
        question=req.question,
        top_k=req.top_k,
        collection=req.collection,
        persist_dir=req.persist_dir,
        hybrid=req.hybrid,
        filters=req.filters,
    )
    _log_event(
        "info",
        "query_completed",
        endpoint="/query",
        client_id=client_id,
        collection=cfg.vector_store.collection,
        top_k=req.top_k,
        hybrid=req.hybrid,
        sources=len(out["sources"]),
    )
    return out


@app.post("/delete")
async def delete_items(
    req: DeleteRequest,
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory."),
    request: Optional[Request] = None,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    cfg = _load_config_with_overrides(collection=collection, persist_dir=persist_dir)
    client_id = _authorize_request(
        cfg,
        endpoint="/delete",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    pipe = RAGPipeline(cfg)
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
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory."),
    request: Optional[Request] = None,
    authorization: Optional[str] = Header(None, alias="Authorization"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    if not req.confirm:
        return JSONResponse({"error": "Set confirm=true to purge"}, status_code=400)
    cfg = _load_config_with_overrides(collection=collection, persist_dir=persist_dir)
    client_id = _authorize_request(
        cfg,
        endpoint="/purge",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
    )
    pipe = RAGPipeline(cfg)
    pipe.purge_vector_store()
    _log_event(
        "info",
        "purge_completed",
        endpoint="/purge",
        client_id=client_id,
        collection=cfg.vector_store.collection,
    )
    return {"purged": True}


def run(config: Optional[RAGConfig] = None) -> None:
    import uvicorn

    cfg = config or _load_config()
    uvicorn.run(app, host=cfg.api.host, port=cfg.api.port)


if __name__ == "__main__":
    run()
