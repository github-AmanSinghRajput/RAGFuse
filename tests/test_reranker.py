# tests/test_reranker.py
"""Reranking: which passages reach the LLM, and the local model behind it."""
import sys
import types

import pytest

from ragfuse.config import RAGConfig
from ragfuse.models import Document, RerankerError
from ragfuse.pipeline import RAGPipeline
from ragfuse.providers.registry import create_reranker
from tests.test_pipeline import _HybridStore, _pipeline


class _ByLength:
    """A reranker that prefers long passages, so its order is easy to see."""

    def __init__(self):
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, [d.content for d in documents]))
        return [float(len(d.content)) for d in documents]


class _Store:
    """Returns its passages in the order they were stored, like a search by meaning would."""

    def __init__(self, n=30):
        self.docs = [Document("x" * i, {"source": f"{i}.txt"}) for i in range(1, n + 1)]
        self.asked_for = []

    def similarity_search(self, query_embedding, k=5, filters=None):
        self.asked_for.append(k)
        return [(d, 1.0) for d in self.docs[:k]]


def _reranking_pipeline(n=30, **rerank):
    pipe = _pipeline()
    pipe.config = RAGConfig(llm={"provider": "ollama", "model": "m"}, rerank=rerank)
    pipe.vector_store = _Store(n)
    pipe.reranker = _ByLength()
    return pipe


def _lengths(docs):
    return [len(d.content) for d in docs]


def test_without_reranking_the_store_decides():
    pipe = _reranking_pipeline()

    resp = pipe.ask("q", k=3)

    assert _lengths(resp.sources) == [1, 2, 3]
    assert pipe.vector_store.asked_for == [3]
    assert pipe.reranker.calls == []


def test_reranking_looks_at_four_times_as_many_and_keeps_the_best_first():
    pipe = _reranking_pipeline()

    resp = pipe.ask("q", k=3, rerank=True)

    assert pipe.vector_store.asked_for == [12]
    assert _lengths(resp.sources) == [12, 11, 10]
    assert pipe.reranker.calls == [("q", ["x" * i for i in range(1, 13)])]


def test_the_llm_reads_the_reranked_passages():
    pipe = _reranking_pipeline()
    seen = []
    pipe.llm.generate_response = lambda q, docs, **kw: seen.extend(docs) or types.SimpleNamespace(text="a", model_name="m")

    pipe.ask("q", k=2, rerank=True)

    assert _lengths(seen) == [8, 7]


def test_the_setting_turns_it_on_and_an_argument_overrides_it():
    pipe = _reranking_pipeline(enabled=True)

    assert _lengths(pipe.get_similar_documents("q", k=2)) == [8, 7]
    assert _lengths(pipe.get_similar_documents("q", k=2, rerank=False)) == [1, 2]


def test_a_search_that_finds_nothing_does_not_call_the_reranker():
    pipe = _reranking_pipeline(n=0)

    assert pipe.ask("q", rerank=True).sources == []
    assert pipe.reranker.calls == []


def test_equal_scores_keep_the_order_of_the_search():
    pipe = _reranking_pipeline()
    pipe.reranker.score = lambda query, documents: [0.0] * len(documents)

    assert _lengths(pipe.get_similar_documents("q", k=3, rerank=True)) == [1, 2, 3]


def test_reranking_works_with_hybrid_search():
    pipe = _reranking_pipeline()
    pipe.vector_store = _HybridStore()

    pipe.get_similar_documents("q", k=3, rerank=True, alpha=0.3)

    assert pipe.vector_store.calls == [{"filters": None, "query_text": "q", "alpha": 0.3}]


# ---- settings -----------------------------------------------------------------

def test_reranking_is_off_by_default_with_a_small_english_model():
    rerank = RAGConfig.from_sources().rerank

    assert rerank.enabled is False
    assert rerank.model == "cross-encoder/ms-marco-MiniLM-L6-v2"


@pytest.mark.parametrize("value, expected", [("true", True), ("1", True), ("YES", True), ("false", False)])
def test_reranking_settings_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("RAGFUSE_RERANK_ENABLED", value)
    monkeypatch.setenv("RAGFUSE_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

    rerank = RAGConfig.from_sources().rerank

    assert (rerank.enabled, rerank.model) == (expected, "BAAI/bge-reranker-v2-m3")


def test_a_pipeline_has_a_reranker_and_loads_no_model_for_it(monkeypatch):
    from ragfuse import pipeline as module

    monkeypatch.setattr(module, "create_embedding_provider", lambda cfg: object())
    monkeypatch.setattr(module, "create_vector_store", lambda cfg, emb: object())
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # loading it would fail

    pipe = RAGPipeline(RAGConfig(llm={"provider": "ollama"}, rerank={"model": "org/some-model"}))

    assert pipe.reranker.model_name == "org/some-model"


# ---- the local model -------------------------------------------------------------

@pytest.fixture
def cross_encoder(monkeypatch):
    """sentence-transformers with a stand-in model that scores by shared words."""
    from ragfuse.rerankers import huggingface

    loaded = []

    class CrossEncoder:
        def __init__(self, name):
            if name == "org/missing":
                raise OSError("org/missing is not a valid model identifier")
            loaded.append(name)

        def predict(self, pairs, **kwargs):
            assert kwargs.get("show_progress_bar") is False
            return [len(set(q.split()) & set(text.split())) for q, text in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=CrossEncoder))
    monkeypatch.setattr(huggingface, "_loaded", {})
    return loaded


def _reranker(model):
    return create_reranker(RAGConfig(rerank={"model": model}))


def test_the_model_scores_each_passage_against_the_question(cross_encoder):
    docs = [Document("the weather today"), Document("reset your password here")]

    scores = _reranker("org/a").score("reset password", docs)

    assert scores == [0.0, 2.0]
    assert [type(s) for s in scores] == [float, float]


def test_a_model_loads_once_per_process_and_only_when_used(cross_encoder):
    first, second, other = _reranker("org/a"), _reranker("org/a"), _reranker("org/b")
    assert cross_encoder == []

    for reranker in (first, second, first, other):
        reranker.score("q", [Document("d")])

    assert cross_encoder == ["org/a", "org/b"]


def test_a_model_that_cannot_load_says_which_setting_to_check(cross_encoder):
    with pytest.raises(RerankerError, match="org/missing.*RAGFUSE_RERANK_MODEL"):
        _reranker("org/missing").score("q", [Document("d")])
