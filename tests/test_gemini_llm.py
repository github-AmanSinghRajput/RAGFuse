# tests/test_gemini_llm.py
"""GeminiLLM with a stand-in client: no API key, no network."""
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")

from ragfuse.config import RAGConfig
from ragfuse.llms.gemini_llm import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, GeminiLLM
from ragfuse.models import Document, LLMError
from ragfuse.providers.registry import create_llm_provider


def _part(text, thought=None):
    return SimpleNamespace(text=text, thought=thought)


def _reply(*parts, finish="STOP", block_reason=None, model_version="gemini-3.8-flash"):
    candidates = [] if block_reason else [
        SimpleNamespace(content=SimpleNamespace(parts=list(parts)), finish_reason=SimpleNamespace(name=finish))
    ]
    return SimpleNamespace(
        candidates=candidates,
        prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name=block_reason)) if block_reason else None,
        model_version=model_version,
        usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=10, thoughts_token_count=40, total_token_count=140),
        response_id="resp_test",
    )


class _Models:
    def __init__(self, reply):
        self.reply = reply
        self.params = None

    def generate_content(self, **params):
        self.params = params
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _llm(reply=None, **kwargs):
    llm = GeminiLLM(api_key="gemini-test", **kwargs)
    models = _Models(reply or _reply(_part("Paris.")))
    llm.client = SimpleNamespace(models=models)
    return llm, models


DOCS = [Document("France's capital is Paris.", {"source": "a.txt"}), Document("Berlin is in Germany.", {"source": "b.txt"})]


def test_defaults_to_the_newest_stable_flash_with_room_to_think():
    llm, models = _llm()

    llm.generate_response("What is the capital of France?", DOCS)

    assert DEFAULT_MODEL == "gemini-3.8-flash"
    assert models.params["model"] == "gemini-3.8-flash"
    assert models.params["config"]["max_output_tokens"] == DEFAULT_MAX_TOKENS == 16000


def test_prompt_carries_the_context_and_the_question():
    llm, models = _llm()

    llm.generate_response("What is the capital of France?", DOCS)

    contents = models.params["contents"]
    assert "[Doc 1 — a.txt]\nFrance's capital is Paris." in contents
    assert "[Doc 2 — b.txt]\nBerlin is in Germany." in contents
    assert contents.endswith("Question: What is the capital of France?")
    assert "ONLY using the provided context" in models.params["config"]["system_instruction"]


def test_temperature_is_never_sent():
    llm, models = _llm()

    llm.generate_response("q", DOCS, temperature=0.9)

    assert "temperature" not in models.params["config"]


def test_answer_skips_thought_parts():
    llm, _ = _llm(_reply(_part("thinking about it", thought=True), _part("Paris"), _part(" is the capital.")))

    out = llm.generate_response("q", DOCS)

    assert out.text == "Paris is the capital."
    assert out.tokens_used == 140
    assert out.finish_reason == "STOP"
    assert out.model_name == "gemini-3.8-flash"
    assert out.metadata["provider"] == "gemini"
    assert out.metadata["usage"] == {"prompt_tokens": 90, "output_tokens": 10, "thought_tokens": 40}


def test_custom_model_system_prompt_max_tokens_and_extra_params():
    llm, models = _llm(model="gemini-3.5-flash-lite", max_tokens=4000)

    llm.generate_response(
        "q", DOCS, system_prompt="Answer in French.", max_tokens=800,
        extra_params={"thinking_config": {"thinking_level": "low"}},
    )

    assert models.params["model"] == "gemini-3.5-flash-lite"
    config = models.params["config"]
    assert config["system_instruction"] == "Answer in French."
    assert config["max_output_tokens"] == 800
    assert config["thinking_config"] == {"thinking_level": "low"}


def test_a_blocked_question_is_a_clear_error():
    llm, _ = _llm(_reply(block_reason="SAFETY"))

    with pytest.raises(LLMError, match="Gemini blocked the question.*SAFETY"):
        llm.generate_response("q", DOCS)


def test_a_blocked_answer_is_a_clear_error():
    llm, _ = _llm(_reply(finish="PROHIBITED_CONTENT"))

    with pytest.raises(LLMError, match="Gemini stopped the answer.*PROHIBITED_CONTENT"):
        llm.generate_response("q", DOCS)


def test_cut_off_before_any_answer_names_the_setting():
    llm, _ = _llm(_reply(_part("still thinking", thought=True), finish="MAX_TOKENS"))

    with pytest.raises(LLMError, match="RAGFUSE_LLM_MAX_TOKENS"):
        llm.generate_response("q", DOCS)


def test_cut_off_after_some_text_returns_it_with_a_warning(caplog):
    llm, _ = _llm(_reply(_part("Paris is"), finish="MAX_TOKENS"))

    with caplog.at_level("WARNING", logger="ragfuse.llms.gemini_llm"):
        out = llm.generate_response("q", DOCS)

    assert (out.text, out.finish_reason) == ("Paris is", "MAX_TOKENS")
    assert "RAGFUSE_LLM_MAX_TOKENS" in caplog.text


def test_api_failures_become_llm_errors():
    llm, _ = _llm(RuntimeError("boom"))

    with pytest.raises(LLMError, match="Gemini request failed: boom"):
        llm.generate_response("q", DOCS)


def test_no_key_anywhere_names_the_variable(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM()


def test_the_key_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-from-env")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert GeminiLLM().client is not None


# ---- registry ---------------------------------------------------------------


def test_registry_uses_gemini_defaults_when_model_and_max_tokens_are_unset(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-from-env")

    llm = create_llm_provider(RAGConfig(llm={"provider": "gemini"}))

    assert isinstance(llm, GeminiLLM)
    assert (llm.model, llm.max_tokens) == ("gemini-3.8-flash", 16000)


def test_registry_passes_the_ragfuse_key_and_settings():
    llm = create_llm_provider(
        RAGConfig(llm={"provider": "gemini", "api_key_gemini": "k", "model": "gemini-3.6-flash", "max_tokens": 3000})
    )

    assert (llm.model, llm.max_tokens) == ("gemini-3.6-flash", 3000)
