import sys, types
import pytest

# ---- stub torch ----
class T:
    def __init__(self):
        self.float16 = "fp16"
        self.bfloat16 = "bf16"
        self.float32 = "fp32"
        class CUDA: 
            @staticmethod
            def is_available(): return False
        self.cuda = CUDA()
        class B:
            @staticmethod
            def is_available(): return False
        class Backends:
            mps = B()
        self.backends = Backends()

# ---- stub transformers ----
class _Tok:
    eos_token_id = 2
    pad_token_id = 2
    def encode(self, s, add_special_tokens=False): return [1] * max(1, len(s)//10)
def _tok_from_pretrained(*a, **k): return _Tok()
class _Model: pass
def _model_from_pretrained(*a, **k): return _Model()
class _Pipe:
    def __init__(self, *a, **k): pass
    def __call__(self, prompt, **kw):
        return [{"generated_text": "offline fake reply for RAGFuse"}]
tf = types.SimpleNamespace(
    AutoTokenizer=types.SimpleNamespace(from_pretrained=_tok_from_pretrained),
    AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=_model_from_pretrained),
    pipeline=lambda *a, **k: _Pipe(),
)
from ragfuse.llms.hf_local_llm import HFLocalLLM
from ragfuse.models import Document

def test_hf_local_generate_response(monkeypatch):
    # torch and transformers are imported lazily, so the fakes only need to
    # exist while this test runs.
    monkeypatch.setitem(sys.modules, "torch", T())
    monkeypatch.setitem(sys.modules, "transformers", tf)
    llm = HFLocalLLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", temperature=0.0, max_tokens=64)
    out = llm.generate_response("What is RAGFuse?", [Document("Small doc", {"source":"a.txt"})])
    assert "offline fake reply" in out.text
    assert out.model_name.startswith("TinyLlama")


def _transformers_like_real(calls):
    """Fakes that keep transformers' rule: a model placed by device_map
    cannot also be given a pipeline `device`."""
    class _PlacedModel:
        pass

    def _model(*a, **k):
        calls["model_kwargs"] = k
        m = _PlacedModel()
        if k.get("device_map") is not None:
            m.hf_device_map = {"": "mps"}
        return m

    def _pipeline(task, model=None, tokenizer=None, device=None, **k):
        if getattr(model, "hf_device_map", None) is not None and device is not None:
            raise ValueError("The model has been loaded with `accelerate` and therefore cannot be moved")
        calls["pipeline_device"] = device
        return _Pipe()

    return types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=_tok_from_pretrained),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=_model),
        pipeline=_pipeline,
    )


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_hf_local_loads_on_an_accelerator(monkeypatch, device):
    calls = {}
    monkeypatch.setitem(sys.modules, "torch", T())
    monkeypatch.setitem(sys.modules, "transformers", _transformers_like_real(calls))

    llm = HFLocalLLM(model="tiny", device=device, dtype="float16")

    assert calls["model_kwargs"]["device_map"] == "auto"
    assert calls["model_kwargs"]["dtype"] == "fp16"
    assert "torch_dtype" not in calls["model_kwargs"]
    assert "offline fake reply" in llm.generate_response("q", []).text


def test_hf_local_runs_on_cpu(monkeypatch):
    calls = {}
    monkeypatch.setitem(sys.modules, "torch", T())
    monkeypatch.setitem(sys.modules, "transformers", _transformers_like_real(calls))

    HFLocalLLM(model="tiny", device="cpu")

    assert calls["model_kwargs"]["device_map"] is None
    assert calls["pipeline_device"] == "cpu"
