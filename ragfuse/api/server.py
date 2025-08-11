from fastapi import FastAPI, UploadFile, Form, Query, File
from typing import List, Optional
import uvicorn
import os

from ..config import RAGConfig
from ..pipeline import RAGPipeline

app = FastAPI(title="RAGFuse API")

cfg = RAGConfig.from_sources()
pipe = RAGPipeline(cfg)


@app.post("/ingest", summary="Ingest documents into the knowledge base")
async def ingest_files(
    files: List[UploadFile] = File(
        ..., description="One or more .txt or .pdf files to add to the knowledge base."
    ),
    collection: str | None = Form(
        None, description="Optional collection name to store these documents in."
    ),
):
    cfg = RAGConfig.from_sources()
    pipe = RAGPipeline(cfg)

    texts = []
    for file in files:
        content = await file.read()
        texts.append(content.decode("utf-8"))

    report = pipe.add_documents(texts, collection=collection)
    return report


@app.get("/query", summary="Query the knowledge base")
async def query_docs(
    question: str = Query(..., description="Your question in plain English."),
    top_k: int = Query(3, description="Number of top matching chunks to retrieve."),
    collection: str | None = Query(
        None, description="Optional collection name to search within."
    ),
):
    cfg = RAGConfig.from_sources()
    pipe = RAGPipeline(cfg)
    resp = pipe.ask(question, k=top_k, collection=collection)
    return {
        "answer": resp.answer,
        "sources": [s.metadata.get("source") for s in resp.sources],
    }


def run():
    uvicorn.run(app, host=cfg.api.host, port=cfg.api.port)


if __name__ == "__main__":
    run()
