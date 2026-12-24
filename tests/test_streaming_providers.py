# tests/test_streaming_providers.py
"""
Every provider's stream_response(), through its real SDK, against a server on this
machine that writes the provider's own streaming format. No key, no network.
"""
import json
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ragfuse.models import Document, LLMError, LLMResponse

WAIT = object()  # the server stops here until the test has read the first piece
CUT = object()  # the connection drops here
DOCS = [Document("France's capital is Paris.", {"source": "a.txt"})]
QUESTION = "What is the capital of France?"


class _Standin(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script, status, content_type):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.script, self.status, self.content_type = script, status, content_type
        self.requests = []
        self.first_piece_read = threading.Event()
        self.reader_left = threading.Event()
        self.waited_in_vain = False
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"

    def handle_error(self, request, client_address):
        pass  # a client that hangs up is part of the tests


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        srv.requests.append({"path": self.path, "body": body})
        self.close_connection = True
        self.send_response(srv.status)
        self.send_header("content-type", srv.content_type)
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for part in srv.script:
            if part is WAIT:
                srv.waited_in_vain = not srv.first_piece_read.wait(5)
            elif part is CUT:
                return
            else:
                data = part.encode()
                try:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                except OSError:
                    srv.reader_left.set()
                    return
        self.wfile.write(b"0\r\n\r\n")


def _sse(data, event=None):
    return (f"event: {event}\n" if event else "") + f"data: {json.dumps(data)}\n\n"


# ---- one description per provider: how to build it, and how its API streams ----------

class OpenAI:
    content_type = "text/event-stream"
    path = "/chat/completions"
    result = {"tokens_used": 21, "model_name": "m-1", "finish_reason": "stop"}

    @staticmethod
    def llm(url):
        from ragfuse.llms.openai_llm import OpenAILLM

        return OpenAILLM(api_key="k", model="m-1", base_url=url)

    @staticmethod
    def _chunk(delta, finish=None):
        return _sse({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m-1",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    start = staticmethod(lambda: [OpenAI._chunk({"role": "assistant", "content": ""})])
    text = staticmethod(lambda t: OpenAI._chunk({"content": t}))

    @staticmethod
    def end():
        usage = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m-1", "choices": [],
                 "usage": {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 21}}
        return [OpenAI._chunk({}, "stop"), _sse(usage), "data: [DONE]\n\n"]


class Claude:
    content_type = "text/event-stream"
    path = "/v1/messages"
    result = {"tokens_used": 21, "model_name": "m-1", "finish_reason": "end_turn"}

    @staticmethod
    def llm(url):
        pytest.importorskip("anthropic")
        from ragfuse.llms.anthropic_llm import AnthropicLLM

        return AnthropicLLM(api_key="k", model="m-1", base_url=url)

    @staticmethod
    def start():
        message = {"id": "msg", "type": "message", "role": "assistant", "model": "m-1", "content": [],
                   "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 18, "output_tokens": 1}}
        return [
            _sse({"type": "message_start", "message": message}, "message_start"),
            _sse({"type": "content_block_start", "index": 0,
                  "content_block": {"type": "thinking", "thinking": "", "signature": ""}}, "content_block_start"),
            _sse({"type": "content_block_delta", "index": 0,
                  "delta": {"type": "thinking_delta", "thinking": "weighing it"}}, "content_block_delta"),
            _sse({"type": "content_block_stop", "index": 0}, "content_block_stop"),
            _sse({"type": "content_block_start", "index": 1,
                  "content_block": {"type": "text", "text": ""}}, "content_block_start"),
        ]

    @staticmethod
    def text(t):
        return _sse({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": t}},
                    "content_block_delta")

    @staticmethod
    def end(stop_reason="end_turn", stop_details=None):
        return [
            _sse({"type": "content_block_stop", "index": 1}, "content_block_stop"),
            _sse({"type": "message_delta", "usage": {"output_tokens": 3},
                  "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details}},
                 "message_delta"),
            _sse({"type": "message_stop"}, "message_stop"),
        ]


class Gemini:
    content_type = "text/event-stream"
    path = "/models/m-1:streamGenerateContent"  # after the API version, which the SDK picks
    result = {"tokens_used": 21, "model_name": "m-1-001", "finish_reason": "STOP"}

    @staticmethod
    def llm(url):
        pytest.importorskip("google.genai")
        from ragfuse.llms.gemini_llm import GeminiLLM

        return GeminiLLM(api_key="k", model="m-1", base_url=url)

    @staticmethod
    def _chunk(parts, **candidate):
        return _sse({"candidates": [{"content": {"role": "model", "parts": parts}, **candidate}],
                     "modelVersion": "m-1-001", "responseId": "r"})

    start = staticmethod(lambda: [Gemini._chunk([{"text": "weighing it", "thought": True}])])
    text = staticmethod(lambda t: Gemini._chunk([{"text": t}]))

    @staticmethod
    def end(finish="STOP"):
        return [_sse({"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": finish}],
                      "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 3, "thoughtsTokenCount": 3,
                                        "totalTokenCount": 21},
                      "modelVersion": "m-1-001", "responseId": "r"})]


class Ollama:
    content_type = "application/x-ndjson"
    path = "/api/chat"
    result = {"tokens_used": 21, "model_name": "m-1", "finish_reason": "stop"}

    @staticmethod
    def llm(url):
        from ragfuse.llms.ollama_llm import OllamaLLM

        return OllamaLLM(base_url=url, model="m-1")

    start = staticmethod(lambda: [])
    text = staticmethod(
        lambda t: json.dumps({"model": "m-1", "message": {"role": "assistant", "content": t}, "done": False}) + "\n"
    )

    @staticmethod
    def end():
        return [json.dumps({"model": "m-1", "message": {"role": "assistant", "content": ""}, "done": True,
                            "done_reason": "stop", "prompt_eval_count": 18, "eval_count": 3}) + "\n"]


PROVIDERS = [OpenAI, Claude, Gemini, Ollama]
every_provider = pytest.mark.parametrize("api", PROVIDERS, ids=lambda p: p.__name__)


@pytest.fixture
def serve():
    servers = []

    def start(api, script, status=200, content_type=None):
        server = _Standin(script, status, content_type or api.content_type)
        servers.append(server)
        return server, api.llm(server.url)

    yield start
    for server in servers:
        server.first_piece_read.set()
        server.shutdown()
        server.server_close()


def _read(stream):
    """What arrived, and the error that ended it, if one did."""
    got = []
    try:
        for item in stream:
            got.append(item)
    except LLMError as error:
        return got, error
    return got, None


# ---- every provider ---------------------------------------------------------------

@every_provider
def test_words_arrive_while_the_answer_is_still_being_written(api, serve):
    server, llm = serve(api, [*api.start(), api.text("Paris"), WAIT, api.text(" — café"), api.text("\nyes."), *api.end()])

    stream = llm.stream_response(QUESTION, DOCS)
    first = next(stream)
    server.first_piece_read.set()
    *rest, final = stream

    assert not server.waited_in_vain, "the first piece only came once the answer was complete"
    assert [first, *rest] == ["Paris", " — café", "\nyes."]
    assert isinstance(final, LLMResponse)
    assert final.text == "Paris — café\nyes."
    assert {name: getattr(final, name) for name in api.result} == api.result


@every_provider
def test_the_request_carries_the_context_and_asks_for_a_stream(api, serve):
    server, llm = serve(api, [*api.start(), api.text("ok"), *api.end()])

    list(llm.stream_response(QUESTION, DOCS, system_prompt="Answer in French.", max_tokens=77))

    (request,) = server.requests
    sent = json.dumps(request["body"])
    assert request["path"].split("?")[0].endswith(api.path)
    assert "France's capital is Paris." in sent and QUESTION in sent
    assert "Answer in French." in sent and "77" in sent
    if api is not Gemini:  # there the path says it
        assert request["body"]["stream"] is True


@every_provider
def test_a_reader_that_leaves_closes_the_connection(api, serve):
    def endless():
        yield from api.start()
        until = time.monotonic() + 5
        while time.monotonic() < until:
            yield api.text("more ")
            time.sleep(0.01)

    server, llm = serve(api, endless())

    stream = llm.stream_response(QUESTION, DOCS)
    next(stream)
    stream.close()

    assert server.reader_left.wait(3), "the provider kept writing to nobody"


@every_provider
def test_a_connection_that_drops_is_an_error_after_the_pieces(api, serve):
    _, llm = serve(api, [*api.start(), api.text("Paris is"), CUT])

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == ["Paris is"]
    assert isinstance(error, LLMError)


@every_provider
def test_a_refused_request_is_an_llm_error_before_any_piece(api, serve):
    refusal = json.dumps({"error": {"message": "no such model", "type": "invalid_request_error", "code": 400}})
    _, llm = serve(api, [refusal], status=400, content_type="application/json")

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == []
    assert "no such model" in str(error)


@pytest.mark.parametrize("api", [Claude, Gemini, Ollama], ids=lambda p: p.__name__)
def test_an_answer_that_just_stops_is_not_passed_off_as_complete(api, serve):
    _, llm = serve(api, [*api.start(), api.text("Paris is")])  # ends without the provider's closing message

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == ["Paris is"]
    assert "before the answer was complete" in str(error)


# ---- one provider -----------------------------------------------------------------

def test_openai_token_counts_are_asked_for_at_openai_only(serve):
    server, llm = serve(OpenAI, [*OpenAI.start(), OpenAI.text("ok"), *OpenAI.end()])

    list(llm.stream_response(QUESTION, DOCS))
    assert "stream_options" not in server.requests[0]["body"]  # some compatible servers refuse it

    asked = {}
    official = OpenAI.llm(None)
    official.client.chat.completions.create = lambda **params: asked.update(params) or nullcontext(())
    list(official.stream_response(QUESTION, DOCS))
    assert asked["stream_options"] == {"include_usage": True}


def test_openai_extra_params_win(serve):
    server, llm = serve(OpenAI, [*OpenAI.start(), OpenAI.text("ok"), *OpenAI.end()])

    list(llm.stream_response(QUESTION, DOCS, temperature=0.7, extra_params={"seed": 3, "temperature": 0.1}))

    assert (server.requests[0]["body"]["seed"], server.requests[0]["body"]["temperature"]) == (3, 0.1)


def test_claude_refusing_halfway_is_an_error(serve):
    details = {"type": "refusal", "category": "cyber", "explanation": None}
    _, llm = serve(Claude, [*Claude.start(), Claude.text("First,"), *Claude.end("refusal", details)])

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == ["First,"]
    assert "declined to answer (category: cyber)" in str(error)


def test_claude_uses_server_side_fallbacks_when_streaming_too():
    anthropic = pytest.importorskip("anthropic")
    from ragfuse.llms.anthropic_llm import AnthropicLLM

    llm = AnthropicLLM(api_key="k")
    sent = {}

    def stream(**params):
        sent.update(params)
        raise anthropic.APIConnectionError(request=None)

    llm.client.beta.messages.stream = stream
    _, error = _read(llm.stream_response(QUESTION, DOCS))

    assert isinstance(error, LLMError)
    assert (sent["fallbacks"], sent["betas"]) == ("default", ["server-side-fallback-2026-07-01"])


@pytest.mark.parametrize("finish, message", [("SAFETY", "stopped the answer"), ("MAX_TOKENS", None)])
def test_gemini_ends_a_stream_like_a_full_answer(serve, caplog, finish, message):
    _, llm = serve(Gemini, [*Gemini.start(), Gemini.text("Paris"), *Gemini.end(finish)])

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got[0] == "Paris"
    if message:
        assert message in str(error)
    else:
        assert got[-1].finish_reason == "MAX_TOKENS" and "cut off" in caplog.text


def test_gemini_blocking_the_question_is_an_error(serve):
    _, llm = serve(Gemini, [_sse({"promptFeedback": {"blockReason": "SAFETY"}, "modelVersion": "m-1-001"})])

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == []
    assert "blocked the question (SAFETY)" in str(error)


def test_ollama_reporting_an_error_halfway(serve):
    _, llm = serve(Ollama, [Ollama.text("Paris"), json.dumps({"error": "model runner has unexpectedly stopped"}) + "\n"])

    got, error = _read(llm.stream_response(QUESTION, DOCS))

    assert got == ["Paris"]
    assert "model runner has unexpectedly stopped" in str(error)


def test_ollama_not_running_says_where_it_looked():
    got, error = _read(Ollama.llm("http://127.0.0.1:9").stream_response(QUESTION, DOCS))

    assert got == []
    assert "http://127.0.0.1:9" in str(error)
