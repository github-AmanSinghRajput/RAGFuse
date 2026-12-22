# tests/test_filters.py
"""The shared filter language every vector store receives."""
import pytest

from ragfuse.filters import FilterError, normalize


@pytest.mark.parametrize(
    "given, expected",
    [
        (None, None),
        ({}, None),
        ({"source": "a.txt"}, {"source": {"$eq": "a.txt"}}),
        ({"chunk_index": 0}, {"chunk_index": {"$eq": 0}}),
        ({"draft": False}, {"draft": {"$eq": False}}),
        ({"source": {"$ne": "a.txt"}}, {"source": {"$ne": "a.txt"}}),
        ({"score": {"$gte": 0.5}}, {"score": {"$gte": 0.5}}),
        ({"source": {"$in": ["a", "b"]}}, {"source": {"$in": ["a", "b"]}}),
        ({"source": {"$nin": ["a"]}}, {"source": {"$nin": ["a"]}}),
        # Several top-level keys mean AND; Chroma needs it spelled as $and.
        (
            {"source": "a.txt", "chunk_index": 0},
            {"$and": [{"source": {"$eq": "a.txt"}}, {"chunk_index": {"$eq": 0}}]},
        ),
        # Several operators on one field mean AND as well.
        (
            {"chunk_index": {"$gt": 1, "$lt": 5}},
            {"$and": [{"chunk_index": {"$gt": 1}}, {"chunk_index": {"$lt": 5}}]},
        ),
        # The 1.0 Weaviate spelling keeps working.
        ({"source": {"in": ["a", "b"]}}, {"source": {"$in": ["a", "b"]}}),
        # A one-item $and/$or is just that item (Chroma rejects one-item lists).
        ({"$or": [{"source": "a"}]}, {"source": {"$eq": "a"}}),
        (
            {"$or": [{"source": "a"}, {"$and": [{"chunk_index": {"$gte": 1}}, {"draft": True}]}]},
            {
                "$or": [
                    {"source": {"$eq": "a"}},
                    {"$and": [{"chunk_index": {"$gte": 1}}, {"draft": {"$eq": True}}]},
                ]
            },
        ),
    ],
)
def test_normalize(given, expected):
    assert normalize(given) == expected


def test_normalize_is_idempotent():
    once = normalize({"source": "a", "chunk_index": {"$gt": 1, "$lt": 5}})
    assert normalize(once) == once


@pytest.mark.parametrize(
    "bad, mentions",
    [
        ({"source": {"$regex": "x"}}, "$regex"),
        ({"source": {"$in": "a"}}, "$in"),
        ({"source": {"$in": []}}, "$in"),
        ({"source": {"$in": [{"x": 1}]}}, "$in"),
        ({"chunk_index": {"$gt": "1"}}, "$gt"),
        ({"chunk_index": {"$lt": True}}, "$lt"),
        ({"$and": []}, "$and"),
        ({"$and": "x"}, "$and"),
        ({"$not": [{"a": 1}]}, "$not"),
        ({"source": {"nested": "dict"}}, "source"),
        ({"source": None}, "source"),
        ({"": "x"}, "field"),
        ({"source": {}}, "source"),
    ],
)
def test_normalize_rejects_bad_filters(bad, mentions):
    with pytest.raises(FilterError) as err:
        normalize(bad)
    assert mentions in str(err.value)


def test_filter_error_is_a_value_error():
    assert issubclass(FilterError, ValueError)


def test_non_dict_filter_is_rejected():
    with pytest.raises(FilterError):
        normalize(["source", "a"])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("op", ["$eq", "$gt"])
def test_numbers_no_store_can_hold_are_rejected(op, value):
    # Python reads NaN and Infinity from JSON, so an API caller can send them.
    with pytest.raises(FilterError, match="'n' needs"):
        normalize({"n": {op: value}})


def test_a_list_of_whole_and_decimal_numbers_becomes_one_type():
    values = normalize({"n": {"$in": [1, 2.5, True, "x"]}})["n"]["$in"]

    assert values == [1.0, 2.5, True, "x"]
    assert [type(v) for v in values] == [float, float, bool, str]
