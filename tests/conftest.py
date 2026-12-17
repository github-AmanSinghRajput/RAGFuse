import os
import sys

import pytest

# Ensure project root is on sys.path so `import ragfuse` works when running tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """Keep a developer's .env (real keys, other providers) out of every test."""
    for name in list(os.environ):
        if name.startswith("RAGFUSE_") or name.startswith("PINECONE_") or name == "OLLAMA_BASE_URL":
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
