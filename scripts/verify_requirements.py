#!/usr/bin/env python
from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version

PKGS = [
    # Core
    ("langchain_core", "langchain-core"),
    ("langchain_huggingface", "langchain-huggingface"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("langchain_chroma", "langchain-chroma"),
    ("chromadb", "chromadb"),
    ("sentence_transformers", "sentence-transformers"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("openai", "openai"),
    ("pypdf", "pypdf"),
    ("docx", "python-docx"),
    ("dotenv", "python-dotenv"),
    ("pydantic", "pydantic"),
    ("yaml", "pyyaml"),
    ("typer", "typer"),
    ("tqdm", "tqdm"),
    ("requests", "requests"),
    # Extras: pip install "ragfuse-ai[api,pinecone,weaviate,hf-local]"
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("multipart", "python-multipart"),
    ("pinecone", "pinecone"),
    ("weaviate", "weaviate-client"),
    ("accelerate", "accelerate"),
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
        print("\nSome packages are missing. Optional ones come with extras:")
        print('  pip install "ragfuse-ai[api,pinecone,weaviate,hf-local]"')
        print("\nIn a clone of the repo:")
        print("  poetry install --all-extras")
    else:
        print("\nAll listed requirements are importable.")

if __name__ == "__main__":
    main()

