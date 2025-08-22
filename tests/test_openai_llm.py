# tests/test_openai_llm.py
import sys, types
from typing import List

# ---- stub the optional dep BEFORE importing our code ----
openai_stub = types.ModuleType("openai")

class _StubOpenAI:
    def __init__(self, *args, **kwargs):
        class _Completions:
            @staticmethod
            def create(model, messages, temperature, max_tokens):
                class _Msg: pass
                class _Choice: pass
                class _Usage: pass
                class _Resp: pass

                _msg = _Msg()
                _msg.content = "Hello from fake model!"

                _choice = _Choice()
                _choice.message = _msg
                _choice.finish_reason = "stop"

                _usage = _Usage()
                _usage.total_tokens = 42

                r = _Resp()
                r.choices = [_choice]
                r.model = model
                r.usage = _usage
                return r

        class _Chat:
            def __init__(self):
                self.completions = _Completions()

        self.chat = _Chat()

openai_stub.OpenAI = _StubOpenAI
sys.modules["openai"] = openai_stub
# ---------------------------------------------------------

from ragfuse.llms.openai_llm import OpenAILLM  # now safe to import

class _FakeChatCompletion:
    def __init__(self, text: str, model_name: str = "gpt-4o"):
        self._text = text
        self.model = model_name

    def create(self, *args, **kwargs):
        class _Choice:
            def __init__(self, content):
                self.message = types.SimpleNamespace(content=content)
        class _Usage:
            def __init__(self):
                self.prompt_tokens = 42
                self.completion_tokens = 10
                self.total_tokens = 52
        return types.SimpleNamespace(
            choices=[_Choice(self._text)],
            model=self.model,
            usage=_Usage(),
        )

class _FakeClient:
    def __init__(self, reply_text: str, model_name: str = "gpt-4o"):
        self.chat = types.SimpleNamespace(completions=_FakeChatCompletion(reply_text, model_name))

def test_openai_prompt_assembly(monkeypatch):
    llm = OpenAILLM(model="gpt-4o", temperature=0.1, api_key="sk-test")

    # swap network client with fake
    # llm._client = _FakeClient("Hello from fake model!", "gpt-4o")  # type: ignore[attr-defined]

    class _Doc:
        def __init__(self, content, metadata=None):
            self.content = content
            self.metadata = metadata or {}

    docs: List[_Doc] = [
        _Doc("Chunk A about RAG", {"source": "a.txt"}),
        _Doc("Chunk B about pipelines", {"source": "b.txt"}),
    ]

    out = llm.generate_response("What is RAG?", docs)
    assert "fake model!" in out.text
    assert out.model_name == "gpt-4o"
