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


# ---- streaming ------------------------------------------------------------------

class _WordTokenizer:
    """Token n is the nth word. Enough for transformers' own streamer to work with."""
    words = ["", "The", " capital", " is", " Paris."]
    pad_token_id = eos_token_id = 0

    def decode(self, ids, **kwargs):
        assert kwargs == {"skip_special_tokens": True}
        return "".join(self.words[int(i)] for i in ids)

    def encode(self, text, add_special_tokens=False):
        return text.split()


def _streaming_llm(generate):
    llm = object.__new__(HFLocalLLM)
    llm.model_name, llm.temperature, llm.max_tokens = "tiny", 0.0, 64
    llm.tokenizer, llm._pipe = _WordTokenizer(), generate
    return llm


def _write(streamer, *tokens):
    import torch

    for token in tokens:
        streamer.put(torch.tensor([token]))


def test_hf_local_streams_words_while_the_model_is_still_writing():
    import threading

    first_read = threading.Event()
    asked = {}

    def generate(prompt, streamer=None, stopping_criteria=None, **options):
        asked.update(options, prompt=prompt)
        _write(streamer, 9)  # the prompt, which the streamer skips
        _write(streamer, 1, 2)
        asked["waited_in_vain"] = not first_read.wait(5)
        _write(streamer, 3, 4)
        streamer.end()

    stream = _streaming_llm(generate).stream_response("q", [Document("Small doc", {"source": "a.txt"})], max_tokens=7)
    first = next(stream)
    first_read.set()
    *rest, final = stream

    assert asked["waited_in_vain"] is False
    assert "".join([first, *rest]) == final.text == "The capital is Paris."
    assert (final.model_name, final.finish_reason) == ("tiny", "stop")
    assert "Small doc" in asked["prompt"] and asked["max_new_tokens"] == 7


def test_hf_local_failing_halfway_is_an_error_not_a_hang():
    def generate(prompt, streamer=None, **options):
        _write(streamer, 9)
        _write(streamer, 1, 2, 3)
        raise RuntimeError("out of memory")

    from ragfuse.models import LLMError

    got = []
    with pytest.raises(LLMError, match="out of memory"):
        for piece in _streaming_llm(generate).stream_response("q", []):
            got.append(piece)

    assert "".join(got).startswith("The capital")


def test_hf_local_stops_writing_when_the_reader_leaves():
    import threading
    import time

    stopped = threading.Event()

    def generate(prompt, streamer=None, stopping_criteria=None, **options):
        _write(streamer, 9)
        until = time.monotonic() + 5
        while time.monotonic() < until:
            _write(streamer, 2)
            if any(criterion(None, None) for criterion in stopping_criteria):
                stopped.set()
                break
        streamer.end()

    stream = _streaming_llm(generate).stream_response("q", [])
    next(stream)
    stream.close()

    assert stopped.is_set()
