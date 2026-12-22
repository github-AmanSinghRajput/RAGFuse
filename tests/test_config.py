import pytest
from pathlib import Path

from ragfuse.config import RAGConfig


def test_from_sources_prefers_dict_over_yaml_over_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_COLLECTION", "env-collection")

    yaml_path = tmp_path / "ragfuse.yaml"
    yaml_path.write_text(
        "vector_store:\n"
        "  collection: yaml-collection\n",
        encoding="utf-8",
    )

    cfg = RAGConfig.from_sources(
        dict_config={"vector_store": {"collection": "dict-collection"}},
        yaml_path=yaml_path,
    )

    assert cfg.vector_store.collection == "dict-collection"


def test_from_sources_uses_yaml_when_dict_override_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_COLLECTION", "env-collection")

    yaml_path = tmp_path / "ragfuse.yaml"
    yaml_path.write_text(
        "vector_store:\n"
        "  collection: yaml-collection\n",
        encoding="utf-8",
    )

    cfg = RAGConfig.from_sources(yaml_path=Path(yaml_path))

    assert cfg.vector_store.collection == "yaml-collection"


def test_weaviate_env_settings(monkeypatch):
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_HOST", "grpc.example.com")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_WEAVIATE_GRPC_PORT", "50052")
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA", "0.25")

    vs = RAGConfig.from_sources().vector_store

    assert vs.weaviate_grpc_host == "grpc.example.com"
    assert vs.weaviate_grpc_port == 50052
    assert vs.weaviate_hybrid_alpha == 0.25


def test_weaviate_defaults():
    vs = RAGConfig.from_sources().vector_store

    assert vs.weaviate_grpc_host is None
    assert vs.weaviate_grpc_port is None
    assert vs.weaviate_hybrid_alpha == 0.5


def test_weaviate_alpha_out_of_range_is_rejected(monkeypatch):
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_WEAVIATE_HYBRID_ALPHA", "1.5")

    with pytest.raises(ValueError, match="weaviate_hybrid_alpha"):
        RAGConfig.from_sources()


def test_hybrid_alpha_env_setting(monkeypatch):
    monkeypatch.setenv("RAGFUSE_VECTOR_STORE_HYBRID_ALPHA", "0.7")

    assert RAGConfig.from_sources().vector_store.hybrid_alpha == 0.7


def test_numbers_from_the_environment_are_numbers(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("RAGFUSE_API_PORT", "9001")
    monkeypatch.setenv("RAGFUSE_LLM_MAX_TOKENS", " 512 ")
    monkeypatch.setenv("RAGFUSE_LLM_TEMPERATURE", "0.3")

    cfg = RAGConfig.from_sources()

    assert (cfg.api.port, cfg.llm.max_tokens, cfg.llm.temperature) == (9001, 512, 0.3)
    assert [type(v) for v in (cfg.api.port, cfg.llm.max_tokens, cfg.llm.temperature)] == [int, int, float]
