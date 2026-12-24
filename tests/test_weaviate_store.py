# tests/test_weaviate_store.py
"""WeaviateStore helpers that need no running Weaviate server."""
import time
import uuid

import pytest

weaviate = pytest.importorskip("weaviate")
pytest.importorskip("weaviate.classes")  # v4 client only

from weaviate.classes.config import DataType
from weaviate.classes.query import Filter

from ragfuse.models import VectorStoreError
from ragfuse.retrievers import weaviate_store as ws


# ---- collection names ------------------------------------------------------

@pytest.mark.parametrize(
    "collection, override, expected",
    [
        ("demo-v1", None, "RAGFuse_demo_v1"),  # '-' is not allowed in Weaviate names
        ("default", None, "RAGFuse_default"),  # exactly what 1.0 created
        ("Team_2", None, "RAGFuse_Team_2"),
        ("demo", "MyDocs", "MyDocs"),          # weaviate_class pins one collection
    ],
)
def test_collection_name_mapping(collection, override, expected):
    assert ws.weaviate_collection_name(collection, override) == expected


# ---- connecting -------------------------------------------------------------

class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return "client"


@pytest.fixture
def connectors(monkeypatch):
    cloud, custom = _Recorder(), _Recorder()
    monkeypatch.setattr(ws.weaviate, "connect_to_weaviate_cloud", cloud)
    monkeypatch.setattr(ws.weaviate, "connect_to_custom", custom)
    return cloud, custom


@pytest.mark.parametrize("url", ["https://abc.weaviate.cloud", "https://old.weaviate.network"])
def test_connect_routes_cloud(connectors, url):
    cloud, custom = connectors

    assert ws.connect(url, api_key="key-1") == "client"

    assert custom.calls == []
    assert cloud.calls[0]["cluster_url"] == url
    assert cloud.calls[0]["auth_credentials"].api_key == "key-1"


def test_cloud_without_api_key_is_a_clear_error(connectors):
    with pytest.raises(VectorStoreError, match="API key"):
        ws.connect("https://abc.weaviate.cloud")


@pytest.mark.parametrize(
    "url, grpc_host, grpc_port, expected",
    [
        (
            "http://localhost:8080", None, None,
            dict(http_host="localhost", http_port=8080, http_secure=False,
                 grpc_host="localhost", grpc_port=50051, grpc_secure=False),
        ),
        (
            "https://w.example.com", None, None,
            dict(http_host="w.example.com", http_port=443, http_secure=True,
                 grpc_host="w.example.com", grpc_port=50051, grpc_secure=True),
        ),
        (
            "http://w.example.com", None, None,
            dict(http_host="w.example.com", http_port=80, http_secure=False,
                 grpc_host="w.example.com", grpc_port=50051, grpc_secure=False),
        ),
        (
            "https://w.example.com:8443", "grpc.example.com", 443,
            dict(http_host="w.example.com", http_port=8443, http_secure=True,
                 grpc_host="grpc.example.com", grpc_port=443, grpc_secure=True),
        ),
    ],
)
def test_connect_routes_custom(connectors, url, grpc_host, grpc_port, expected):
    cloud, custom = connectors

    ws.connect(url, grpc_host=grpc_host, grpc_port=grpc_port)

    assert cloud.calls == []
    call = custom.calls[0]
    assert {k: call[k] for k in expected} == expected
    assert call["auth_credentials"] is None


def test_connect_sends_api_key_to_self_hosted(connectors):
    _, custom = connectors

    ws.connect("http://localhost:8080", api_key="key-2")

    assert custom.calls[0]["auth_credentials"].api_key == "key-2"


@pytest.mark.parametrize("url", ["localhost:8080", "ftp://x", ""])
def test_connect_rejects_malformed_urls(connectors, url):
    with pytest.raises(VectorStoreError, match="URL"):
        ws.connect(url)


def test_connect_failure_names_url_and_grpc_port():
    started = time.monotonic()

    with pytest.raises(VectorStoreError) as err:
        ws.connect("http://127.0.0.1:1")

    assert time.monotonic() - started < 15
    assert "http://127.0.0.1:1" in str(err.value)
    assert "50051" in str(err.value)


# ---- metadata -----------------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        ("a", DataType.TEXT),
        (True, DataType.BOOL),  # bool before int: True is an int in Python
        (3, DataType.NUMBER),  # not INT: the next chunk's value may be 3.5
        (2.5, DataType.NUMBER),
        (["a", "b"], DataType.TEXT_ARRAY),
        (None, None),
        ({"a": 1}, None),
        ([1, 2], None),
        ([], None),
    ],
)
def test_infer_data_type(value, expected):
    assert ws.infer_data_type(value) == expected


@pytest.mark.parametrize(
    "key, expected",
    [("source", "source"), ("Author", "author"), ("URL", "uRL"), ("_x", "_x")],
)
def test_property_name_lowercases_the_first_letter_like_weaviate(key, expected):
    assert ws.property_name(key) == expected


def test_storable_metadata_uses_weaviate_names():
    assert ws.storable_metadata({"Author": "Dana", "Text": "clash", "Id": "clash"}) == {"author": "Dana"}


def test_storable_metadata_keeps_simple_fields_and_skips_the_rest():
    meta = {
        "source": "a.pdf",
        "chunk_index": 2,
        "page_range": None,         # PDF chunks carry this as None
        "tags": ["x", "y"],
        "nested": {"a": 1},
        "bad-name": "x",            # not a valid Weaviate property name
        "text": "clash",            # reserved: holds the chunk itself
        "id": "clash",
        "vector": "clash",
        "score": 0.5,
    }

    assert ws.storable_metadata(meta) == {
        "source": "a.pdf",
        "chunk_index": 2,
        "tags": ["x", "y"],
        "score": 0.5,
    }


@pytest.mark.parametrize(
    "value, data_type, fits",
    [
        (3, DataType.NUMBER, True),
        (3.5, DataType.NUMBER, True),
        (3, DataType.INT, True),  # chunk_index, and fields made by RAGFuse 1.2 or earlier
        (3.5, DataType.INT, False),
        (True, DataType.INT, False),
        (True, DataType.NUMBER, False),
        ("3", DataType.NUMBER, False),
        ("a", DataType.TEXT, True),
    ],
)
def test_which_values_an_existing_field_takes(value, data_type, fits):
    assert ws._fits(value, data_type) is fits


@pytest.mark.parametrize(
    "stored, read",
    [(2020.0, 2020), (-3.0, -3), (0.0, 0), (2020.5, 2020.5), (1e300, 1e300), (float("inf"), float("inf")),
     (2020, 2020), (True, True), ("2020.0", "2020.0")],
)
def test_whole_numbers_come_back_as_whole_numbers(stored, read):
    value = ws.read_value(stored)

    assert value == read and type(value) is type(read)


# ---- filters -------------------------------------------------------------------

def _shape(f):
    if f is None:
        return None
    if hasattr(f, "filters"):
        return (f.operator, [_shape(c) for c in f.filters])
    return (f.target, f.operator, f.value)


P = Filter.by_property


@pytest.mark.parametrize(
    "normalized, expected",
    [
        (None, None),
        ({"source": {"$eq": "a"}}, P("source").equal("a")),
        ({"source": {"$ne": "a"}}, P("source").not_equal("a")),
        ({"n": {"$gt": 1}}, P("n").greater_than(1)),
        ({"n": {"$gte": 1}}, P("n").greater_or_equal(1)),
        ({"n": {"$lt": 1}}, P("n").less_than(1)),
        ({"n": {"$lte": 1.5}}, P("n").less_or_equal(1.5)),
        ({"source": {"$in": ["a", "b"]}}, P("source").contains_any(["a", "b"])),
        # contains_none would need Weaviate 1.33
        ({"source": {"$nin": ["a"]}}, P("source").not_equal("a")),
        ({"source": {"$nin": ["a", "b"]}}, Filter.all_of([P("source").not_equal("a"), P("source").not_equal("b")])),
        ({"Author": {"$eq": "Dana"}}, P("author").equal("Dana")),
        (
            {"$and": [{"source": {"$eq": "a"}}, {"n": {"$gt": 1}}]},
            Filter.all_of([P("source").equal("a"), P("n").greater_than(1)]),
        ),
        (
            {"$or": [{"source": {"$eq": "a"}}, {"$and": [{"n": {"$gt": 1}}, {"n": {"$lt": 5}}]}]},
            Filter.any_of(
                [P("source").equal("a"), Filter.all_of([P("n").greater_than(1), P("n").less_than(5)])]
            ),
        ),
    ],
)
def test_filter_translation(normalized, expected):
    assert _shape(ws.to_weaviate_filter(normalized)) == _shape(expected)


def test_filter_fields_lists_every_field():
    where = {"$or": [{"source": {"$eq": "a"}}, {"$and": [{"n": {"$gt": 1}}, {"tag": {"$in": ["x"]}}]}]}

    assert ws.filter_fields(where) == {"source", "n", "tag"}
    assert ws.filter_fields({"Author": {"$eq": "Dana"}}) == {"author"}
    assert ws.filter_fields(None) == set()


# ---- scores and ids -------------------------------------------------------------

@pytest.mark.parametrize(
    "metric, distance, score",
    [("cosine", 0.25, 0.75), ("l2-squared", 2.0, -2.0), ("dot", -3.0, 3.0)],
)
def test_score_mapping(metric, distance, score):
    assert ws.score_from_distance(metric, distance) == pytest.approx(score)


def test_unknown_metric_is_rejected():
    with pytest.raises(ValueError):
        ws.score_from_distance("manhattan", 1.0)


def test_object_uuid():
    given = str(uuid.uuid4())

    assert ws.object_uuid(given) == given
    assert ws.object_uuid("chunk-1") == ws.object_uuid("chunk-1")
    assert uuid.UUID(ws.object_uuid("chunk-1"))
    assert ws.object_uuid(None) != ws.object_uuid(None)


def test_the_1_0_class_name_keyword_still_names_the_collection(monkeypatch):
    monkeypatch.setattr(ws, "connect", lambda *args: object())
    monkeypatch.setattr(ws.WeaviateStore, "_ensure_collection", lambda self: None)

    with pytest.warns(DeprecationWarning, match="collection_name"):
        store = ws.WeaviateStore(url="http://localhost:8080", api_key=None, class_name="LegacyDocs")

    assert store.collection_name == "LegacyDocs"


# ---- conditions Weaviate would reject ---------------------------------------------

PROPS = {"source": DataType.TEXT, "n": DataType.INT, "x": DataType.NUMBER, "ok": DataType.BOOL, "when": DataType.DATE}


@pytest.mark.parametrize(
    "where, expected",
    [
        ({"source": {"$eq": "a"}}, {"source": {"$eq": "a"}}),
        ({"nope": {"$eq": "a"}}, False),
        ({"nope": {"$ne": "a"}}, True),
        ({"$or": [{"nope": {"$gt": 1}}, {"source": {"$eq": "a"}}]}, {"source": {"$eq": "a"}}),
        ({"$or": [{"nope": {"$nin": [1]}}, {"source": {"$eq": "a"}}]}, True),
        ({"$and": [{"nope": {"$eq": 1}}, {"source": {"$eq": "a"}}]}, False),
        ({"$and": [{"nope": {"$ne": 1}}, {"source": {"$ne": "a"}}, {"n": {"$gt": 1}}]},
         {"$and": [{"source": {"$ne": "a"}}, {"n": {"$gt": 1}}]}),
        ({"$and": [{"nope": {"$ne": 1}}, {"nope": {"$ne": 2}}]}, True),
        ({"n": {"$in": [1, "x", True]}}, {"n": {"$in": [1]}}),  # True is not the number 1
        ({"ok": {"$eq": 1}}, False),
        ({"n": {"$gt": -2.5}}, {"n": {"$gte": -2}}),
        ({"n": {"$lt": 2.5}}, {"n": {"$lte": 2}}),
        ({"n": {"$lt": 2.0}}, {"n": {"$lt": 2.0}}),
        # A decimal field takes decimals only, or the client sends the list as whole numbers.
        ({"x": {"$in": [2020, 2020.5, "a"]}}, {"x": {"$in": [2020.0, 2020.5]}}),
        ({"x": {"$gt": 1.5}}, {"x": {"$gt": 1.5}}),
        ({"when": {"$eq": "2026-01-01T00:00:00Z"}}, {"when": {"$eq": "2026-01-01T00:00:00Z"}}),
    ],
    ids=str,
)
def test_prune_filter(where, expected):
    assert ws.prune_filter(where, PROPS) == expected


@pytest.mark.parametrize("op, value", [("$eq", 2), ("$lt", 2), ("$in", [2, 3]), ("$nin", [2, 3.5])])
def test_numbers_for_a_decimal_field_are_sent_as_decimals(op, value):
    sent = ws.prune_filter({"x": {op: value}}, PROPS)["x"][op]

    assert sent == value
    assert {type(v) for v in (sent if isinstance(sent, list) else [sent])} == {float}
