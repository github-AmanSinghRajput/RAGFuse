# tests/test_streaming.py
"""ask_stream(): the answer in pieces, then the same response ask() gives."""
from typing import Iterator

import pytest

from ragfuse.filters import FilterError
from ragfuse.interfaces import LLMProvider
from ragfuse.models import LLMError, LLMResponse, RAGResponse
from tests.test_pipeline import _pipeline


class _StreamingLLM(LLMProvider):
    def __init__(self, pieces=("Paris", " is the", " capital."), fail_after=None):
        self.pieces, self.fail_after, self.calls, self.closed = pieces, fail_after, [], False

    def generate_response(self, query, context_documents, **kwargs):
        return LLMResponse(text="".join(self.pieces), model_name="m-1")

    def stream_response(self, query, context_documents, **kwargs) -> Iterator:
        self.calls.append((query, [d.content for d in context_documents], kwargs))
        try:
            for i, piece in enumerate(self.pieces):
                if i == self.fail_after:
                    raise LLMError("connection lost")
                yield piece
            yield LLMResponse(text="".join(self.pieces), model_name="m-1")
        finally:
            self.closed = True


def _streaming_pipeline(llm=None):
    pipe = _pipeline("ollama")
    pipe.add_documents(["The capital of France is Paris."])
    pipe.llm = llm or _StreamingLLM()
    return pipe


def test_pieces_arrive_first_and_the_full_response_last():
    pipe = _streaming_pipeline()

    *pieces, resp = pipe.ask_stream("What is the capital of France?")

    assert pieces == ["Paris", " is the", " capital."]
    assert isinstance(resp, RAGResponse)
    assert resp.answer == "Paris is the capital."
    assert [d.metadata["source"] for d in resp.sources] == ["inline"]
    assert resp.metadata == {"llm_model": "m-1", "provider": "ollama"}


def test_the_last_item_equals_what_ask_returns():
    pipe = _streaming_pipeline()

    asked = pipe.ask("q", k=1)
    *_, streamed = pipe.ask_stream("q", k=1)

    asked.processing_time = streamed.processing_time = 0
    assert streamed == asked


def test_every_option_reaches_the_search_and_the_llm():
    pipe = _streaming_pipeline()
    searched = {}
    pipe.get_similar_documents = lambda q, **kw: searched.update(kw) or []

    list(
        pipe.ask_stream(
            "q", system_prompt="s", k=2, temperature=0.2, max_tokens=9, extra_llm_params={"seed": 1},
            hybrid=True, alpha=0.4, filters={"a": 1}, rerank=True,
        )
    )

    assert searched == {"k": 2, "hybrid": True, "alpha": 0.4, "filters": {"a": 1}, "rerank": True}
    assert pipe.llm.calls == [
        ("q", [], {"system_prompt": "s", "temperature": 0.2, "max_tokens": 9, "extra_params": {"seed": 1}})
    ]


def test_a_bad_filter_fails_at_the_call_not_at_the_first_word():
    with pytest.raises(FilterError):
        _streaming_pipeline().ask_stream("q", filters={"a": {"$regex": "x"}})


def test_an_error_halfway_reaches_the_reader_after_the_pieces():
    pipe = _streaming_pipeline(_StreamingLLM(fail_after=2))
    got = []

    with pytest.raises(LLMError, match="connection lost"):
        for item in pipe.ask_stream("q"):
            got.append(item)

    assert got == ["Paris", " is the"]


def test_a_reader_that_leaves_early_closes_the_provider_stream():
    pipe = _streaming_pipeline()

    stream = pipe.ask_stream("q")
    assert next(stream) == "Paris"
    stream.close()

    assert pipe.llm.closed is True


class _OwnLLM(LLMProvider):
    """A provider written before 1.3."""

    def generate_response(self, query, context_documents, *, system_prompt=None, temperature=None, max_tokens=None,
                          streaming=False, extra_params=None):
        return LLMResponse(text="All at once.", model_name="own")


class _NotEvenASubclass:
    def generate_response(self, query, context_documents, **kwargs):
        return LLMResponse(text="All at once.", model_name="own")


@pytest.mark.parametrize("llm", [_OwnLLM, _NotEvenASubclass])
def test_a_provider_without_streaming_answers_in_one_piece(llm):
    *pieces, resp = _streaming_pipeline(llm()).ask_stream("q")

    assert pieces == ["All at once."]
    assert (resp.answer, resp.metadata["llm_model"]) == ("All at once.", "own")


def test_an_empty_answer_gives_no_empty_piece():
    llm = _OwnLLM()
    llm.generate_response = lambda *a, **k: LLMResponse(text="", model_name="own")

    items = list(_streaming_pipeline(llm).ask_stream("q"))

    assert [type(i) for i in items] == [RAGResponse]
