# ragfuse/cli.py
from __future__ import annotations
import os
import typer
from typing import Optional, List
from pathlib import Path

from .config import RAGConfig
from .pipeline import RAGPipeline

app = typer.Typer(help="RAGFuse CLI — ingest docs and ask questions over them.")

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

    return RAGConfig.from_sources(
        dict_config=dict_overrides if dict_overrides else None,
        yaml_path=str(yaml_path) if yaml_path else None,
    )

@app.command()
def ingest(
    paths: List[str] = typer.Argument(..., help="One or more file paths (txt/pdf) or raw strings."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", "-n", help="Vector-store collection name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", "-p", help="Chroma persist directory."),
):
    """
    Ingest documents into the configured vector store.
    """
    cfg = build_config(config, collection, persist_dir)
    pipe = RAGPipeline(cfg)
    report = pipe.add_documents(paths)
    typer.echo(report)

@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question."),
    k: Optional[int] = typer.Option(None, "--k", help="Top-k docs to retrieve."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file."),
    collection: Optional[str] = typer.Option(None, "--collection", "-n", help="Vector-store collection name."),
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", "-p", help="Chroma persist directory."),
):
    """
    Ask a question against the knowledge base.
    """
    cfg = build_config(config, collection, persist_dir)
    pipe = RAGPipeline(cfg)
    resp = pipe.ask(question, k=k)
    typer.echo("\nAnswer:\n" + resp.answer + "\n")
    typer.echo("Sources:")
    for i, s in enumerate(resp.sources, 1):
        src = (s.metadata or {}).get("source")
        typer.echo(f"  [{i}] {src}")

def main():
    app()

if __name__ == "__main__":
    main()
