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
