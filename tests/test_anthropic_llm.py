# tests/test_anthropic_llm.py
"""AnthropicLLM with a stand-in client: no API key, no network."""
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic")

from ragfuse.llms.anthropic_llm import AnthropicLLM, DEFAULT_MODEL
from ragfuse.models import Document, LLMError


def _reply(*blocks, stop_reason="end_turn", stop_details=None, model="claude-opus-5-5"):
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        stop_details=stop_details,
        model=model,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        _request_id="req_test",
    )


def _text(text):
    return SimpleNamespace(type="text", text=text)


class _Endpoint:
    def __init__(self, reply):
        self.reply = reply
        self.params = None

    def create(self, **params):
        self.params = params
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _llm(reply=None, **kwargs):
    llm = AnthropicLLM(api_key="sk-ant-test", **kwargs)
    plain = _Endpoint(reply or _reply(_text("Paris.")))
    beta = _Endpoint(reply or _reply(_text("Paris.")))
    llm.client = SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta))
    return llm, plain, beta


DOCS = [Document("France's capital is Paris.", {"source": "a.txt"}), Document("Berlin is in Germany.", {"source": "b.txt"})]


def test_defaults_to_the_current_opus_with_room_to_think():
    llm, _, beta = _llm()

    llm.generate_response("What is the capital of France?", DOCS)

    assert DEFAULT_MODEL == "claude-opus-5-5"
    assert beta.params["model"] == "claude-opus-5-5"
    assert beta.params["max_tokens"] == 16000


def test_prompt_carries_the_context_and_the_question():
    llm, _, beta = _llm()

    llm.generate_response("What is the capital of France?", DOCS)

    user = beta.params["messages"][0]
    assert user["role"] == "user"
    assert "[Doc 1 — a.txt]\nFrance's capital is Paris." in user["content"]
    assert "[Doc 2 — b.txt]\nBerlin is in Germany." in user["content"]
    assert user["content"].endswith("Question: What is the capital of France?")
    assert "ONLY using the provided context" in beta.params["system"]


def test_refusals_fall_back_on_the_server_by_default():
    llm, plain, beta = _llm()

    llm.generate_response("q", DOCS)

    assert plain.params is None
    assert beta.params["betas"] == ["server-side-fallback-2026-07-01"]
    assert beta.params["fallbacks"] == "default"


def test_a_custom_base_url_uses_the_plain_endpoint(monkeypatch):
    llm, plain, beta = _llm(base_url="https://gateway.example.com")

    llm.generate_response("q", DOCS)

    assert beta.params is None
    assert "fallbacks" not in plain.params and "betas" not in plain.params


def test_temperature_is_never_sent():
    llm, _, beta = _llm()

    llm.generate_response("q", DOCS, temperature=0.9)

    assert "temperature" not in beta.params


def test_answer_is_the_text_blocks_only():
    reply = _reply(
        SimpleNamespace(type="thinking", thinking=""),
        _text("Paris"),
        SimpleNamespace(type="fallback"),
        _text(" is the capital."),
    )
    llm, _, _ = _llm(reply)

    out = llm.generate_response("q", DOCS)

    assert out.text == "Paris is the capital."
    assert out.tokens_used == 120
    assert out.finish_reason == "end_turn"
    assert out.model_name == "claude-opus-5-5"
    assert out.metadata["provider"] == "anthropic"
    assert out.metadata["usage"] == {"input_tokens": 100, "output_tokens": 20}


def test_model_name_reports_the_model_that_answered():
    llm, _, _ = _llm(_reply(_text("ok"), model="claude-opus-4-8"))

    assert llm.generate_response("q", DOCS).model_name == "claude-opus-4-8"


def test_custom_model_system_prompt_max_tokens_and_extra_params():
    llm, _, beta = _llm(model="claude-sonnet-5-5", max_tokens=2000)

    llm.generate_response(
        "q", DOCS, system_prompt="Answer in French.", max_tokens=500, extra_params={"output_config": {"effort": "low"}}
    )

    assert beta.params["model"] == "claude-sonnet-5-5"
    assert beta.params["system"] == "Answer in French."
    assert beta.params["max_tokens"] == 500
    assert beta.params["output_config"] == {"effort": "low"}


def test_a_refusal_is_a_clear_error():
    details = SimpleNamespace(category="cyber", explanation="Declined.")
    llm, _, _ = _llm(_reply(stop_reason="refusal", stop_details=details))

    with pytest.raises(LLMError, match="declined.*cyber"):
        llm.generate_response("q", DOCS)


def test_cut_off_before_any_answer_names_the_setting():
    llm, _, _ = _llm(_reply(SimpleNamespace(type="thinking", thinking=""), stop_reason="max_tokens"))

    with pytest.raises(LLMError, match="RAGFUSE_LLM_MAX_TOKENS"):
        llm.generate_response("q", DOCS)


def test_cut_off_after_some_text_returns_it_with_a_warning(caplog):
    llm, _, _ = _llm(_reply(_text("Paris is"), stop_reason="max_tokens"))

    with caplog.at_level("WARNING", logger="ragfuse.llms.anthropic_llm"):
        out = llm.generate_response("q", DOCS)

    assert out.text == "Paris is"
    assert out.finish_reason == "max_tokens"
    assert "RAGFUSE_LLM_MAX_TOKENS" in caplog.text


def test_api_failures_become_llm_errors():
    llm, _, _ = _llm(RuntimeError("boom"))

    with pytest.raises(LLMError, match="Anthropic request failed: boom"):
        llm.generate_response("q", DOCS)


def test_empty_context_still_asks():
    llm, _, beta = _llm()

    llm.generate_response("q", [])

    assert "No relevant context found." in beta.params["messages"][0]["content"]


def test_a_gateway_from_the_environment_uses_the_plain_endpoint(monkeypatch):
    # The SDK reads ANTHROPIC_BASE_URL by itself, so RAGFuse's own setting stays empty.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example.com")
    llm, plain, beta = _llm()

    llm.generate_response("q", DOCS)

    assert beta.params is None
    assert "fallbacks" not in plain.params and "betas" not in plain.params


def test_anthropics_own_address_spelled_out_keeps_the_fallbacks():
    llm, plain, beta = _llm(base_url="https://api.anthropic.com/")

    llm.generate_response("q", DOCS)

    assert plain.params is None and beta.params["fallbacks"] == "default"


def _answers_over_http(monkeypatch, base_url, max_tokens):
    """One question through the real SDK, with the network replaced. Returns the answer and the request sent."""
    import json

    import httpx2 as httpx  # what the Claude SDK uses

    sent = []
    message = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Paris."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]

    def handle(request):
        body = json.loads(request.content)
        sent.append((body, request.headers.get("anthropic-beta")))
        headers = {"request-id": "req_http"}
        if body.get("stream"):
            text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
            return httpx.Response(200, text=text, headers={**headers, "content-type": "text/event-stream"})
        done = {**message, "content": [{"type": "text", "text": "Paris."}], "stop_reason": "end_turn"}
        return httpx.Response(200, json=done, headers=headers)

    llm = AnthropicLLM(api_key="sk-ant-test", base_url=base_url, max_tokens=max_tokens)
    llm.client = llm.client.with_options(http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    try:
        return llm.generate_response("q", DOCS), sent
    finally:
        llm.client.close()


@pytest.mark.parametrize("base_url", [None, "https://gateway.example.com"])
@pytest.mark.parametrize("max_tokens, streamed", [(21_333, False), (21_334, True), (64_000, True)])
def test_long_answers_are_streamed_because_the_sdk_refuses_them_otherwise(monkeypatch, base_url, max_tokens, streamed):
    out, [(body, betas)] = _answers_over_http(monkeypatch, base_url, max_tokens)

    assert out.text == "Paris."
    assert out.metadata["request_id"] == "req_http"
    assert (bool(body.get("stream")), body["max_tokens"]) == (streamed, max_tokens)
    assert body.get("fallbacks") == (None if base_url else "default")
    assert ("server-side-fallback-2026-07-01" in (betas or "")) is (base_url is None)


def test_a_request_the_sdk_turns_down_has_its_own_message():
    llm, _, _ = _llm(ValueError("Streaming is required for operations that may take longer than 10 minutes."))

    with pytest.raises(LLMError, match="did not accept this request: Streaming is required"):
        llm.generate_response("q", DOCS)


# ---- registry ---------------------------------------------------------------

from ragfuse.config import RAGConfig
from ragfuse.providers.registry import create_llm_provider


def test_registry_uses_claude_defaults_when_model_and_max_tokens_are_unset():
    llm = create_llm_provider(RAGConfig(llm={"provider": "anthropic"}))

    assert isinstance(llm, AnthropicLLM)
    assert llm.model == "claude-opus-5-5"  # not the shared gpt-4o default
    assert llm.max_tokens == 16000


def test_registry_honours_the_configured_model_and_max_tokens():
    llm = create_llm_provider(
        RAGConfig(llm={"provider": "anthropic", "model": "claude-sonnet-5-5", "max_tokens": 2000})
    )

    assert (llm.model, llm.max_tokens) == ("claude-sonnet-5-5", 2000)


def test_registry_reads_the_model_from_the_environment(monkeypatch):
    monkeypatch.setenv("RAGFUSE_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("RAGFUSE_LLM_MODEL", "claude-haiku-5-5")

    llm = create_llm_provider(RAGConfig.from_sources())

    assert llm.model == "claude-haiku-5-5"
