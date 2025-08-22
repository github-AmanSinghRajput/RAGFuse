from fastapi import FastAPI, UploadFile, Form, Query, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import uvicorn
import json

from ..config import RAGConfig
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from ..pipeline import RAGPipeline

app = FastAPI(title="RAGFuse API")


def _load_config():
    return RAGConfig.from_sources()


class DeleteRequest(BaseModel):
    ids: List[str]


class PurgeRequest(BaseModel):
    confirm: bool = False  # must be true


@app.post("/ingest", summary="Ingest documents into the knowledge base")
async def ingest_files(
    files: List[UploadFile] = File(..., description="One or more .txt or .pdf files"),
    collection: Optional[str] = Form(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Form(None, description="Optional Chroma persist directory (for local dev)."),
):
    # Apply collection/persist_dir overrides if provided
    if collection or persist_dir:
        over: Dict[str, Any] = {"vector_store": {}}
        if collection:
            over["vector_store"]["collection"] = collection
        if persist_dir:
            over["vector_store"]["persist_directory"] = persist_dir
        cfg = RAGConfig.from_sources(dict_config=over)
    else:
        cfg = _load_config()
    pipe = RAGPipeline(cfg)

    paths: List[str] = []
    temps: List[NamedTemporaryFile] = []
    try:
        for f in files:
            suffix = Path(f.filename).suffix if f.filename else ""
            tf = NamedTemporaryFile(delete=False, suffix=suffix)
            temps.append(tf)
            tf.write(await f.read())
            tf.flush()
            paths.append(tf.name)

        report = pipe.add_documents(paths)
        return report
    finally:
        for tf in temps:
            try:
                tf.close()
                os.unlink(tf.name)
            except Exception:
                pass



@app.get("/query", summary="Query the knowledge base")
async def query_docs(
    question: str = Query(..., description="Your question in plain English."),
    top_k: int = Query(3, description="Number of top matching chunks to retrieve."),
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory (for local dev)."),
    hybrid: bool = Query(
        False, description="Use hybrid search when supported (e.g., Weaviate)."
    ),
    filters: Optional[str] = Query(None, description='JSON metadata filter, e.g. {"source": "docs/sample.txt"}'),
):
    if collection or persist_dir:
        over: Dict[str, Any] = {"vector_store": {}}
        if collection:
            over["vector_store"]["collection"] = collection
        if persist_dir:
            over["vector_store"]["persist_directory"] = persist_dir
        cfg = RAGConfig.from_sources(dict_config=over)
    else:
        cfg = _load_config()
    pipe = RAGPipeline(cfg)
    filt: Optional[Dict[str, Any]] = json.loads(filters) if filters else None
    resp = pipe.ask(question, k=top_k, hybrid=hybrid, filters=filt)
    return {
        "answer": resp.answer,
        "sources": [s.metadata.get("source") for s in resp.sources],
    }


@app.post("/delete")
async def delete_items(
    req: DeleteRequest,
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory."),
):
    if collection or persist_dir:
        over: Dict[str, Any] = {"vector_store": {}}
        if collection:
            over["vector_store"]["collection"] = collection
        if persist_dir:
            over["vector_store"]["persist_directory"] = persist_dir
        cfg = RAGConfig.from_sources(dict_config=over)
    else:
        cfg = _load_config()
    pipe = RAGPipeline(cfg)
    pipe.delete_by_ids(req.ids)
    return {"deleted": len(req.ids)}


@app.post("/purge")
async def purge(
    req: PurgeRequest,
    collection: Optional[str] = Query(None, description="Optional collection/namespace name."),
    persist_dir: Optional[str] = Query(None, description="Optional Chroma persist directory."),
):
    if not req.confirm:
        return JSONResponse({"error": "Set confirm=true to purge"}, status_code=400)
    if collection or persist_dir:
        over: Dict[str, Any] = {"vector_store": {}}
        if collection:
            over["vector_store"]["collection"] = collection
        if persist_dir:
            over["vector_store"]["persist_directory"] = persist_dir
        cfg = RAGConfig.from_sources(dict_config=over)
    else:
        cfg = _load_config()
    pipe = RAGPipeline(cfg)
    pipe.purge_vector_store()
    return {"purged": True}


def run():
    cfg = _load_config()
    uvicorn.run(app, host=cfg.api.host, port=cfg.api.port)


if __name__ == "__main__":
    run()
