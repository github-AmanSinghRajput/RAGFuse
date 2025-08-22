#!/usr/bin/env python
from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version

PKGS = [
    # Core
    ("langchain", "langchain"),
    ("chromadb", "chromadb"),
    ("sentence_transformers", "sentence-transformers"),
    ("pypdf", "pypdf"),
    ("dotenv", "python-dotenv"),
    ("langchain_community", "langchain-community"),
    ("langchain_huggingface", "langchain-huggingface"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("langchain_chroma", "langchain-chroma"),
    ("langchain_openai", "langchain-openai"),
    ("openai", "openai"),
    ("pydantic", "pydantic"),
    ("yaml", "pyyaml"),
    ("typer", "typer"),
    ("pinecone", "pinecone-client"),
    ("weaviate", "weaviate-client"),
    ("docx", "python-docx"),
    ("reportlab", "reportlab"),
    # API (optional group)
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
]

def check(pkg_import: str, pkg_name: str):
    try:
        importlib.import_module(pkg_import)
        try:
            ver = version(pkg_name)
        except PackageNotFoundError:
            ver = "installed (version unknown)"
        return True, ver
    except Exception as e:
        return False, str(e)


def main():
    missing = []
    print("RAGFuse requirement check:\n")
    for mod, dist in PKGS:
        ok, info = check(mod, dist)
        status = "OK" if ok else "MISSING"
        print(f"- {dist:<22} [{status}] {info}")
        if not ok:
            missing.append(dist)

    if missing:
        print("\nSome packages are missing. If you use Poetry, try:")
        print("  poetry install --with api")
        print("\nOr install specific ones, e.g.:")
        print("  poetry add " + " ".join(missing))
    else:
        print("\nAll listed requirements are importable.")

if __name__ == "__main__":
    main()

