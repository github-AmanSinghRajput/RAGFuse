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
sys.modules["torch"] = T()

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
sys.modules["transformers"] = tf

from ragfuse.llms.hf_local_llm import HFLocalLLM
from ragfuse.models import Document

def test_hf_local_generate_response():
    llm = HFLocalLLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", temperature=0.0, max_tokens=64)
    out = llm.generate_response("What is RAGFuse?", [Document("Small doc", {"source":"a.txt"})])
    assert "offline fake reply" in out.text
    assert out.model_name.startswith("TinyLlama")
