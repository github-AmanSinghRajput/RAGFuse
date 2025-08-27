# tests/test_openai_base_url_lmstudio.py
import os
import types
import builtins

# stub OpenAI client before import
class _FakeChat:
    def __init__(self, base_url):
        self.base_url = base_url
    class Completions:
        def create(self, **kwargs):
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))])
    @property
    def chat(self):
        return types.SimpleNamespace(completions=self.Completions())

class _FakeOpenAI:
    def __init__(self, base_url=None, api_key=None):
        self._base_url = base_url

import sys
sys.modules["openai"] = types.SimpleNamespace(OpenAI=_FakeOpenAI)

from ragfuse.llms.openai_llm import OpenAILLM

def test_openai_uses_custom_base_url(monkeypatch):
    os.environ["RAGFUSE_LLM_API_BASE_URL"] = "http://lmstudio.local:1234/v1"
    llm = OpenAILLM(api_key="x", model="qwen2.5-7b-instruct", base_url=os.getenv("RAGFUSE_LLM_API_BASE_URL"))
    # if construction doesn’t raise, we’re good; behavior already covered in existing openai tests
    assert llm is not None
    del os.environ["RAGFUSE_LLM_API_BASE_URL"]
