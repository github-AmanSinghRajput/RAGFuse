# tests/test_ollama_llm.py
import json
from types import SimpleNamespace
from ragfuse.llms.ollama_llm import OllamaLLM

class _FakeResp:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200
    def raise_for_status(self): pass
    def json(self):
        # what Ollama returns
        return {
            "model": "qwen2.5:7b-instruct",
            "message": {"role":"assistant","content":"Hello from Ollama test"},
            "done_reason":"stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }

def test_ollama_generate_monkeypatch(monkeypatch):
    captured = {}

    def _fake_post(url, data=None, headers=None, timeout=None):
        captured["url"] = url
        captured["data"] = json.loads(data)
        return _FakeResp(captured["data"])

    import requests
    monkeypatch.setattr(requests, "post", _fake_post)

    llm = OllamaLLM(base_url="http://127.0.0.1:11434", model="qwen2.5:7b-instruct", temperature=0.1, max_tokens=32)
    resp = llm.generate("Say hello")

    # payload assertions
    assert captured["url"].endswith("/api/chat")
    assert captured["data"]["model"] == "qwen2.5:7b-instruct"
    assert captured["data"]["messages"][0]["role"] == "user"
    assert captured["data"]["options"]["num_predict"] == 32
    # response mapping
    assert resp.text == "Hello from Ollama test"
    assert resp.tokens_used == 15
    assert resp.model_name == "qwen2.5:7b-instruct"
    assert resp.finish_reason == "stop"


def test_ollama_gets_the_same_grounded_prompt_as_the_other_providers(monkeypatch):
    import requests
    from ragfuse.llms.prompting import DEFAULT_SYSTEM_PROMPT, context_message
    from ragfuse.models import Document

    sent = []
    monkeypatch.setattr(requests, "post", lambda url, data=None, **kw: sent.append(json.loads(data)) or _FakeResp(None))
    llm = OllamaLLM(base_url="http://127.0.0.1:11434", model="m")
    docs = [Document("Chunk A about RAG", {"source": "a.txt"})]

    llm.generate_response("What is RAG?", docs)
    llm.generate_response("What is RAG?", docs, system_prompt="Answer in French.")

    user = {"role": "user", "content": context_message("What is RAG?", docs)}
    assert sent[0]["messages"] == [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, user]
    assert sent[1]["messages"] == [{"role": "system", "content": "Answer in French."}, user]
