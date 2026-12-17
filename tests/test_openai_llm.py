# tests/test_openai_llm.py
from types import SimpleNamespace

import pytest

import ragfuse.llms.openai_llm as openai_llm
from ragfuse.llms.openai_llm import OpenAILLM
from ragfuse.models import Document, LLMError


class _FakeCompletions:
    def __init__(self, reply: str):
        self.reply = reply
        self.params = None

    def create(self, **params):
        self.params = params
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.reply),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(total_tokens=52),
        )


def _llm_with_fake_client(reply: str = "Hello from fake model!"):
    llm = OpenAILLM(model="gpt-4o", temperature=0.1, api_key="sk-test")
    completions = _FakeCompletions(reply)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return llm, completions


def test_openai_prompt_assembly():
    llm, completions = _llm_with_fake_client()
    docs = [
        Document("Chunk A about RAG", {"source": "a.txt"}),
        Document("Chunk B about pipelines", {"source": "b.txt"}),
    ]

    out = llm.generate_response("What is RAG?", docs)

    assert out.text == "Hello from fake model!"
    assert out.model_name == "gpt-4o"
    assert out.tokens_used == 52
    user_message = completions.params["messages"][1]["content"]
    assert "[Doc 1 — a.txt]\nChunk A about RAG" in user_message
    assert "[Doc 2 — b.txt]\nChunk B about pipelines" in user_message
    assert user_message.endswith("Question: What is RAG?")
    assert completions.params["temperature"] == 0.1


def test_openai_never_invents_an_answer_when_the_client_cannot_chat():
    llm = OpenAILLM(model="gpt-4o", api_key="sk-test")
    llm.client = SimpleNamespace()

    with pytest.raises(LLMError):
        llm.generate_response("What is RAG?", [])


def test_openai_uses_custom_base_url(monkeypatch):
    captured = {}

    class _CapturingOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(openai_llm, "OpenAI", _CapturingOpenAI)

    OpenAILLM(api_key="x", model="qwen2.5-7b-instruct", base_url="http://lmstudio.local:1234/v1")

    assert captured == {"api_key": "x", "base_url": "http://lmstudio.local:1234/v1"}
