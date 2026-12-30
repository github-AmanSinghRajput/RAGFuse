# ragfuse/cli.py
from __future__ import annotations
import os
import json
import typer
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, List
from pathlib import Path

from pydantic import ValidationError

from .config import RAGConfig
from .filters import FilterError, normalize
from .models import ConfigurationError, DocumentProcessingError, RAGFuseError, VectorStoreError, passage_place, source_label
from .pipeline import RAGPipeline
from .utils.processors import read_file

app = typer.Typer(
    help="RAGFuse: read documents and scans, search them, and get answers with their sources.",
    # Local variables hold API keys and database passwords; never print them in a traceback.
    pretty_exceptions_show_locals=False,
)


@contextmanager
def _open_pipeline(cfg: RAGConfig) -> Iterator[RAGPipeline]:
    """The pipeline, closed afterwards. A wrong setting or a database that is down is a message, not a traceback."""
    try:
        pipe = RAGPipeline(cfg)
    except (ConfigurationError, VectorStoreError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    with pipe:
        yield pipe

def _load_config(overrides: Dict[str, Any], yaml_path: Optional[Path]) -> RAGConfig:
    """The settings. One that is missing or mistyped is a message, not a traceback."""
    try:
        return RAGConfig.from_sources(
            dict_config=overrides or None,
            yaml_path=str(yaml_path) if yaml_path else None,
        )
    except ConfigurationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    except ValidationError as exc:
        # Name the setting and what is wrong with it. The value stays out: it can be a key.
        for error in exc.errors(include_input=False, include_url=False):
            typer.echo(f"{'.'.join(map(str, error['loc']))}: {error['msg']}", err=True)
        raise typer.Exit(code=2) from exc

def _parse_kv_filters(kvs: List[str]) -> Dict[str, Any]:
    out = {}
    for pair in kvs or []:
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        k = k.strip()
        v = v.strip()
        # try to coerce types
        if v.lower() in {"true","false"}:
            v = (v.lower() == "true")
        else:
            try:
                if "." in v: v = float(v)
                else: v = int(v)
            except ValueError:
                pass
        out[k] = v
    return out

def _filters(filter_kv: Optional[List[str]], filter_json: Optional[str]) -> Any:
    """The filter from --filter and --filter-json, checked before any model loads so a typo fails fast."""
    try:
        filters: Dict[str, Any] = _parse_kv_filters(filter_kv) if filter_kv else {}
        if filter_json:
            extra = json.loads(filter_json)
            if not isinstance(extra, dict):
                raise FilterError(
                    "--filter-json must be a JSON object, for example '{\"source\": \"a.txt\"}'."
                )
            filters.update(extra)
        return normalize(filters or None)
    except json.JSONDecodeError as exc:
        typer.echo(f"--filter-json is not valid JSON: {exc.msg}", err=True)
        raise typer.Exit(code=2)
    except FilterError as exc:
        typer.echo(f"Invalid filter: {exc}", err=True)
        raise typer.Exit(code=2)

def build_config(
    yaml_path: Optional[Path],
    collection: Optional[str],
    persist_dir: Optional[str],
):
    dict_overrides = {}
    if collection or persist_dir:
        dict_overrides["vector_store"] = {}
        if collection:
            dict_overrides["vector_store"]["collection"] = collection
        if persist_dir:
            dict_overrides["vector_store"]["persist_directory"] = persist_dir

    return _load_config(dict_overrides, yaml_path)


def build_server_config(
    yaml_path: Optional[Path],
    host: Optional[str],
    port: Optional[int],
):
    dict_overrides = {}
    if host or port:
        dict_overrides["api"] = {}
        if host:
            dict_overrides["api"]["host"] = host
        if port is not None:
            dict_overrides["api"]["port"] = port

    return _load_config(dict_overrides, yaml_path)

@app.command()
def read(
    file: Path = typer.Argument(
        ..., exists=True, dir_okay=False,
        help="A pdf, docx, pptx, xlsx, html, md or txt file, or a scan, png or jpg with the ocr extra.",
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", dir_okay=False, help="Save the text to this file."),
):
    """
    Print the text of a file, scans included. No LLM, database or API key.
    """
    if out and out.exists() and out.samefile(file):
        typer.echo(f"{out} is the file to read. Save the text under another name.", err=True)
        raise typer.Exit(code=2)
    try:
        text = read_file(file)
    except DocumentProcessingError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if not text.strip():
        typer.echo(f"{file.name}: no text found.", err=True)
        raise typer.Exit(code=1)
    if not text.endswith("\n"):
        text += "\n"
    if out:
        out.write_text(text, encoding="utf-8")
        typer.echo(f"Saved {out}")
    else:
        typer.echo(text, nl=False)

@app.command()
def ingest(
    paths: List[str] = typer.Argument(..., help="One or more files (pdf, docx, pptx, xlsx, html, md, txt, or a scan, png or jpg with the ocr extra) or raw strings."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", "-n", help="Vector-store collection name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", "-p", help="Chroma persist directory."),
):
    """
    Ingest documents into the configured vector store.
    """
    cfg = build_config(config, collection, persist_dir)
    try:
        with _open_pipeline(cfg) as pipe:
            report = pipe.add_documents(paths)
    except DocumentProcessingError as exc:
        typer.echo(f"Could not ingest: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report)

@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question."),
    k: Optional[int] = typer.Option(None, "--k", help="Top-k docs to retrieve."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", "-n", help="Vector-store collection name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", "-p", help="Chroma persist directory."),
    hybrid: bool = typer.Option(
        False,
        "--hybrid/--no-hybrid",
        help="Hybrid search (keywords + meaning) at the default balance. Weaviate and pgvector; other stores ignore it.",
    ),
    alpha: Optional[float] = typer.Option(
        None,
        "--alpha",
        min=0.0,
        max=1.0,
        help="Hybrid balance, 0 = keywords only, 1 = meaning only. Turns hybrid search on. Weaviate and pgvector.",
    ),
    rerank: Optional[bool] = typer.Option(
        None,
        "--rerank/--no-rerank",
        help="Search wider, then keep the passages that answer best, judged by a local model (91 MB, downloads once). Default: RAGFUSE_RERANK_ENABLED.",
    ),
    filter_kv: List[str] = typer.Option(None, "--filter", help="Metadata filter: key=value (repeatable)"),
    filter_json: Optional[str] = typer.Option(None, "--filter-json", help='Metadata filter as JSON, e.g. \'{"source":"docs/sample.txt"}\''),
):
    """
    Ask a question against the knowledge base.
    """
    where = _filters(filter_kv, filter_json)
    cfg = build_config(config, collection, persist_dir)
    with _open_pipeline(cfg) as pipe:
        try:
            answer = pipe.ask_stream(question, k=k, hybrid=hybrid, alpha=alpha, filters=where, rerank=rerank)
            typer.echo("\nAnswer:")
            for item in answer:
                if isinstance(item, str):
                    typer.echo(item, nl=False)
                else:
                    resp = item  # the full response comes last
        except RAGFuseError as exc:
            typer.echo(f"\n{exc}", err=True)
            raise typer.Exit(code=2 if isinstance(exc, ConfigurationError) else 1) from exc
    typer.echo("\n\nSources:")
    for i, s in enumerate(resp.sources, 1):
        typer.echo(f"  [{i}] {source_label(s.metadata)}")

@app.command()
def search(
    question: str = typer.Argument(..., help="What to look for, in your own words."),
    k: Optional[int] = typer.Option(None, "--k", help="How many passages to show."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", "-n", help="Vector-store collection name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", "-p", help="Chroma persist directory."),
    hybrid: bool = typer.Option(
        False,
        "--hybrid/--no-hybrid",
        help="Hybrid search (keywords + meaning) at the default balance. Weaviate and pgvector; other stores ignore it.",
    ),
    alpha: Optional[float] = typer.Option(
        None,
        "--alpha",
        min=0.0,
        max=1.0,
        help="Hybrid balance, 0 = keywords only, 1 = meaning only. Turns hybrid search on. Weaviate and pgvector.",
    ),
    rerank: Optional[bool] = typer.Option(
        None,
        "--rerank/--no-rerank",
        help="Search wider, then keep the passages that answer best, judged by a local model (91 MB, downloads once). Default: RAGFUSE_RERANK_ENABLED.",
    ),
    filter_kv: List[str] = typer.Option(None, "--filter", help="Metadata filter: key=value (repeatable)"),
    filter_json: Optional[str] = typer.Option(None, "--filter-json", help='Metadata filter as JSON, e.g. \'{"source":"docs/sample.txt"}\''),
    as_json: bool = typer.Option(False, "--json", help="Print JSON, with the spots on the page for scans."),
):
    """
    Show the passages that fit a question, and where they are. No LLM and no API key.
    """
    where = _filters(filter_kv, filter_json)
    cfg = build_config(config, collection, persist_dir)
    with _open_pipeline(cfg) as pipe:
        try:
            found = pipe.get_similar_documents(question, k=k, hybrid=hybrid, alpha=alpha, filters=where, rerank=rerank)
        except RAGFuseError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(json.dumps([{**passage_place(d.metadata), "text": d.content} for d in found], ensure_ascii=False))
        return
    typer.echo("\n\n".join(
        f"[{i}] {source_label(d.metadata)}\n{d.content}" for i, d in enumerate(found, 1)
    ) or "Nothing found.")

@app.command()
def delete(
    ids: List[str] = typer.Argument(..., help="One or more document IDs to delete from the vector store."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", help="Override collection/class name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", help="Override local persist dir."),
):
    """Delete specific documents by ID."""
    cfg = build_config(config, collection, persist_dir)
    with _open_pipeline(cfg) as pipe:
        pipe.delete_by_ids(ids)
    typer.echo({"deleted": len(ids)})


@app.command()
def purge(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", help="Override collection/class name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", help="Override local persist dir."),
    yes: bool = typer.Option(False, "--yes", help="Confirm destructive operation."),
):
    """
    DANGEROUS: Clear the entire collection/class in the vector store.
    For Weaviate, drops & recreates the class. For Pinecone, deletes namespace.
    For Chroma, clears the collection.
    """
    if not yes:
        typer.echo("Refusing to purge without --yes")
        raise typer.Exit(code=1)

    cfg = build_config(config, collection, persist_dir)
    with _open_pipeline(cfg) as pipe:
        pipe.purge_vector_store()
    typer.echo({"purged": True})


@app.command()
def serve(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    host: Optional[str] = typer.Option(None, "--host", help="Override API host."),
    port: Optional[int] = typer.Option(None, "--port", help="Override API port."),
):
    """
    Start the REST API server.
    """
    cfg = build_server_config(config, host, port)
    try:
        from .api.server import run
    except ModuleNotFoundError as exc:
        missing = exc.name or "an optional dependency"
        typer.echo(
            f"Unable to start API server because `{missing}` is not installed. "
            'Install the API extra with: pip install "ragfuse-ai[api]"'
        )
        raise typer.Exit(code=1) from exc

    try:
        run(cfg)
    except ConfigurationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


def main():
    app()

if __name__ == "__main__":
    main()
