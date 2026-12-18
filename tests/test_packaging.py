# tests/test_packaging.py
"""Behaviour that only shows up once RAGFuse is installed from PyPI with few extras."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ragfuse.config import RAGConfig
from ragfuse.models import ConfigurationError

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, cwd: Path, extra_env=None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAGFUSE_")}
    env["PYTHONPATH"] = str(ROOT)
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )


def test_ollama_provider_imports_without_sympy(tmp_path):
    out = _run("import sys; sys.modules['sympy'] = None; import ragfuse.llms.ollama_llm", tmp_path)
    assert out.returncode == 0, out.stderr


def test_registry_imports_without_pinecone_or_weaviate(tmp_path):
    out = _run(
        "import sys; sys.modules['pinecone'] = None; sys.modules['weaviate'] = None; sys.modules['qdrant_client'] = None; "
        "import ragfuse.providers.registry",
        tmp_path,
    )
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize(
    "provider,module", [("pinecone", "pinecone"), ("weaviate", "weaviate"), ("qdrant", "qdrant_client")]
)
def test_missing_vector_store_extra_names_the_pip_install(monkeypatch, provider, module):
    from ragfuse.providers import registry

    extra = provider
    monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.delitem(sys.modules, f"ragfuse.retrievers.{provider}_store", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = RAGConfig(vector_store={"provider": provider, "weaviate_url": "http://localhost:8080"})

    class _Embeddings:
        def get_dimension(self):
            return 3

    with pytest.raises(ConfigurationError, match=rf'pip install "ragfuse-ai\[{extra}\]"'):
        registry.create_vector_store(cfg, _Embeddings())


def test_dotenv_is_read_from_the_working_directory(tmp_path):
    # A script file, not `python -c`: python-dotenv treats -c as an interactive
    # session and would look in the working directory either way.
    (tmp_path / ".env").write_text("RAGFUSE_LLM_MODEL=model-from-project-dotenv\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "import os, ragfuse.config\nprint(os.environ.get('RAGFUSE_LLM_MODEL'))\n", encoding="utf-8"
    )

    env = {k: v for k, v in os.environ.items() if not k.startswith("RAGFUSE_")}
    env["PYTHONPATH"] = str(ROOT)
    out = subprocess.run(
        [sys.executable, "app.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300
    )

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "model-from-project-dotenv"


def test_api_listens_on_this_machine_only_by_default(monkeypatch):
    monkeypatch.delenv("RAGFUSE_API_HOST", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert RAGConfig().api.host == "127.0.0.1"
    assert RAGConfig().api.trust_proxy_headers is False


def test_old_weaviate_client_gets_an_upgrade_hint(monkeypatch):
    """A 1.0 user who upgrades ragfuse-ai alone still has weaviate-client 3."""
    import types

    from ragfuse.models import ConfigurationError
    from ragfuse.providers.registry import create_vector_store

    old = types.ModuleType("weaviate")
    old.__version__ = "3.26.7"  # v3 has no weaviate.classes
    monkeypatch.setitem(sys.modules, "weaviate", old)
    for name in [n for n in sys.modules if n.startswith("weaviate.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, "ragfuse.retrievers.weaviate_store", raising=False)
    cfg = RAGConfig(vector_store={"provider": "weaviate", "weaviate_url": "http://localhost:8080"})

    with pytest.raises(ConfigurationError) as err:
        create_vector_store(cfg, embedding_provider=None)

    assert "weaviate-client 4" in str(err.value)
    assert 'pip install -U "ragfuse-ai[weaviate]"' in str(err.value)


@pytest.mark.parametrize("provider,module", [("anthropic", "anthropic"), ("gemini", "google.genai")])
def test_missing_llm_extra_names_the_pip_install(monkeypatch, provider, module):
    from ragfuse.providers import registry

    monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.delitem(sys.modules, f"ragfuse.llms.{provider}_llm", raising=False)
    cfg = RAGConfig(llm={"provider": provider})

    with pytest.raises(ConfigurationError, match=rf'pip install "ragfuse-ai\[{provider}\]"'):
        registry.create_llm_provider(cfg)
