# tests/test_weaviate_integration.py
"""
WeaviateStore against a real Weaviate server.

Skipped unless RAGFUSE_TEST_WEAVIATE_URL is set, for example:

    docker run -d -p 8080:8080 -p 50051:50051 cr.weaviate.io/semitechnologies/weaviate:1.41.3
    RAGFUSE_TEST_WEAVIATE_URL=http://localhost:8080 pytest tests/test_weaviate_integration.py
"""
import logging
import os
import uuid

import pytest

URL = os.environ.get("RAGFUSE_TEST_WEAVIATE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set RAGFUSE_TEST_WEAVIATE_URL to run")

from ragfuse.models import Document, VectorStoreError

if URL:
    from ragfuse.retrievers.weaviate_store import WeaviateStore, connect


def _vec(text):
    """Deterministic 8-dimension vectors from character counts."""
    v = [0.0] * 8
    for ch in text.lower():
        v[ord(ch) % 8] += 1.0
    return v


@pytest.fixture
def make_store():
    stores = []

    def _make(name=None, **kwargs):
        store = WeaviateStore(url=URL, collection_name=name or f"RAGFuse_t_{uuid.uuid4().hex[:12]}", **kwargs)
        stores.append(store)
        return store

    yield _make
    for store in stores:
        store.close()
    cleanup = connect(URL)
    try:
        cleanup.collections.delete(sorted({s.collection_name for s in stores}))
    finally:
        cleanup.close()


@pytest.fixture
def store(make_store):
    return make_store()


def _add(store, docs):
    store.add_documents(docs, [_vec(d.content) for d in docs])


FRUIT = [
    Document("apples are red", {"source": "fruit.txt", "chunk_index": 0, "page": 1, "price": 1.5}, doc_id="a"),
    Document("bananas are yellow", {"source": "fruit.txt", "chunk_index": 1, "page": 2, "price": 0.5}, doc_id="b"),
    Document("rust has a borrow checker", {"source": "code.txt", "chunk_index": 0, "page": 3, "price": 9.0}, doc_id="c"),
]


def test_add_then_vector_search(store):
    _add(store, FRUIT)

    hits = store.similarity_search(_vec("apples are red"), k=3)

    assert [d.content for d, _ in hits][0] == "apples are red"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)  # cosine score of an identical vector
    assert hits[0][1] >= hits[1][1] >= hits[2][1]
    assert hits[0][0].metadata["source"] == "fruit.txt"
    assert "text" not in hits[0][0].metadata


def test_hybrid_alpha_changes_ranking(store):
    docs = [
        # The rare keyword, but a vector far from the query's.
        Document("zyxquartz", {"source": "rare.txt"}, doc_id="rare"),
        # No keyword match, but the vector closest to the query's.
        Document("abc abc abc", {"source": "near.txt"}, doc_id="near"),
    ]
    store.add_documents(docs, [[0.0] * 7 + [1.0], [1.0] + [0.0] * 7])
    query_vec = [1.0] + [0.0] * 7

    keyword = store.similarity_search(query_vec, k=2, query_text="zyxquartz", alpha=0.0)
    meaning = store.similarity_search(query_vec, k=2, query_text="zyxquartz", alpha=1.0)

    assert keyword[0][0].content == "zyxquartz"
    assert meaning[0][0].content == "abc abc abc"


def test_hybrid_question_with_punctuation(store):
    _add(store, FRUIT)

    hits = store.similarity_search(_vec("apples"), k=2, query_text='what "colour" are apples? (red/green) -- and: why!')

    assert hits[0][0].content == "apples are red"


def test_legacy_query_text_in_filters_still_means_hybrid(store):
    _add(store, FRUIT)

    hits = store.similarity_search([0.0] * 7 + [1.0], k=1, filters={"query_text": "borrow checker"}, alpha=0.0)

    assert hits[0][0].content == "rust has a borrow checker"


@pytest.mark.parametrize(
    "where, expected",
    [
        ({"source": {"$eq": "code.txt"}}, {"c"}),
        ({"source": {"$ne": "code.txt"}}, {"a", "b"}),
        ({"page": {"$gt": 1}}, {"b", "c"}),
        ({"page": {"$gte": 2}}, {"b", "c"}),
        ({"page": {"$lt": 2}}, {"a"}),
        ({"price": {"$lte": 1.5}}, {"a", "b"}),
        ({"source": {"$in": ["code.txt", "other.txt"]}}, {"c"}),
        ({"source": {"$nin": ["code.txt"]}}, {"a", "b"}),
        ({"$and": [{"source": {"$eq": "fruit.txt"}}, {"chunk_index": {"$eq": 1}}]}, {"b"}),
        ({"$or": [{"page": {"$eq": 1}}, {"page": {"$eq": 3}}]}, {"a", "c"}),
    ],
)
def test_every_filter_operator(store, where, expected):
    _add(store, FRUIT)
    ids = {d.metadata["source"] + str(d.metadata["chunk_index"]): k for k, d in zip("abc", FRUIT)}

    hits = store.similarity_search(_vec("apples"), k=10, filters=where)

    found = {ids[d.metadata["source"] + str(d.metadata["chunk_index"])] for d, _ in hits}
    assert found == expected


def test_metadata_round_trip_with_custom_fields(store):
    meta = {"source": "s.txt", "chunk_index": 0, "author": "Dana", "year": 2026, "draft": False, "tags": ["x", "y"]}
    _add(store, [Document("hello there", meta)])

    (doc, _), = store.similarity_search(_vec("hello there"), k=1)

    assert doc.metadata == meta


def test_capitalized_field_is_stored_lowercased_and_filterable(store):
    _add(store, [Document("hello there", {"source": "s.txt", "Author": "Dana"})])

    by_given_name = store.similarity_search(_vec("hello there"), k=1, filters={"Author": "Dana"})
    by_stored_name = store.similarity_search(_vec("hello there"), k=1, filters={"author": "Dana"})

    assert by_given_name[0][0].metadata == {"source": "s.txt", "author": "Dana"}
    assert len(by_stored_name) == 1


def test_text_filters_match_the_exact_value(store):
    _add(store, [Document(f"chunk {i}", {"source": s}) for i, s in enumerate(["fruit.txt", "txt fruit", "code.txt"])])

    eq = store.similarity_search(_vec("chunk"), k=5, filters={"source": "fruit.txt"})
    ne = store.similarity_search(_vec("chunk"), k=5, filters={"source": {"$ne": "code.txt"}})

    assert [d.metadata["source"] for d, _ in eq] == ["fruit.txt"]
    assert sorted(d.metadata["source"] for d, _ in ne) == ["fruit.txt", "txt fruit"]


def test_hybrid_keywords_search_the_chunk_text_only(store):
    docs = [
        Document("nothing to see", {"source": "zyxquartz.txt"}),
        Document("zyxquartz inside", {"source": "plain.txt"}),
    ]
    store.add_documents(docs, [[1.0] + [0.0] * 7, [0.0] * 7 + [1.0]])

    hits = store.similarity_search([1.0] + [0.0] * 7, k=2, query_text="zyxquartz", alpha=0.0)

    assert hits[0][0].content == "zyxquartz inside"
    assert len(hits) == 1  # the file name alone is not a keyword match


def test_collection_made_by_1_0_is_read_and_warns_about_word_filters(make_store, caplog):
    from weaviate.classes.config import Configure, DataType, Property
    from weaviate.classes.data import DataObject

    name = f"RAGFuse_t_{uuid.uuid4().hex[:12]}"
    setup = connect(URL)
    try:
        # The schema RAGFuse 1.0 created: default (word) tokenization everywhere.
        setup.collections.create(
            name,
            properties=[
                Property(name="text", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="chunk_index", data_type=DataType.INT),
            ],
            vector_config=Configure.Vectors.self_provided(),
        )
        setup.collections.use(name).data.insert_many(
            [
                DataObject(
                    properties={"text": "apples are red", "source": "fruit.txt", "chunk_index": 0},
                    vector=_vec("apples are red"),
                )
            ]
        )
    finally:
        setup.close()
    store = make_store(name)

    with caplog.at_level(logging.WARNING, logger="ragfuse.weaviate"):
        hits = store.similarity_search(_vec("apples"), k=1, filters={"source": "fruit.txt"})

    assert hits[0][0].content == "apples are red"
    assert "source" in caplog.text and "re-ingest" in caplog.text


def test_none_and_nested_metadata_are_skipped(store, caplog):
    meta = {"source": "s.pdf", "page_range": None, "nested": {"a": 1}, "numbers": [1, 2]}

    with caplog.at_level(logging.WARNING, logger="ragfuse.weaviate"):
        _add(store, [Document("hello there", meta)])

    (doc, _), = store.similarity_search(_vec("hello there"), k=1)
    assert doc.metadata == {"source": "s.pdf"}


def test_wrong_type_for_existing_field_is_skipped_not_silent(store, caplog):
    _add(store, [Document("one", {"source": "s.txt", "year": 2026})])

    with caplog.at_level(logging.WARNING, logger="ragfuse.weaviate"):
        _add(store, [Document("two", {"source": "s.txt", "year": "next year"})])

    assert "year" in caplog.text
    docs = {d.content: d.metadata for d, _ in store.similarity_search(_vec("two"), k=5)}
    assert docs["two"] == {"source": "s.txt"}
    assert docs["one"]["year"] == 2026


def test_a_whole_number_field_made_by_an_older_version_keeps_working(store, caplog):
    from weaviate.classes.config import DataType, Property

    store.collection.config.add_property(Property(name="year", data_type=DataType.INT))  # as 1.2 made it
    store._load_properties()

    with caplog.at_level(logging.WARNING, logger="ragfuse.weaviate"):
        _add(store, [Document("one", {"source": "s", "year": 2020}), Document("two", {"source": "s", "year": 2020.5})])

    assert "year" in caplog.text
    docs = {d.content: d.metadata for d, _ in store.similarity_search(_vec("one"), k=5)}
    assert docs == {"one": {"source": "s", "year": 2020}, "two": {"source": "s"}}
    hits = store.similarity_search(_vec("one"), k=5, filters={"year": {"$gt": 2019.5}})
    assert [d.content for d, _ in hits] == ["one"]


def test_search_on_new_collection_is_empty(store):
    assert store.similarity_search(_vec("anything"), k=3) == []
    assert store.similarity_search(_vec("anything"), k=3, query_text="anything") == []


def test_filter_on_unknown_field_returns_nothing(store):
    _add(store, FRUIT)

    assert store.similarity_search(_vec("apples"), k=3, filters={"nope": "x"}) == []


def test_delete_purge_and_stats(store):
    _add(store, FRUIT)
    assert store.get_collection_stats()["count"] == 3

    store.delete_documents(["a", "b"])
    assert store.get_collection_stats()["count"] == 1

    store.purge_all()
    stats = store.get_collection_stats()
    assert stats["count"] == 0
    assert stats["collection"] == store.collection_name
    _add(store, FRUIT[:1])  # still usable after a purge
    assert store.get_collection_stats()["count"] == 1


def test_same_doc_id_overwrites(store):
    _add(store, [Document("first", {"source": "s.txt"}, doc_id="same")])
    _add(store, [Document("second", {"source": "s.txt"}, doc_id="same")])

    hits = store.similarity_search(_vec("second"), k=5)

    assert [d.content for d, _ in hits] == ["second"]


def test_failed_object_is_reported(store):
    with pytest.raises(VectorStoreError, match="1 of 2 chunks failed"):
        # The second vector has the wrong length, so Weaviate rejects that object.
        store.add_documents(
            [Document("ok", {"source": "s.txt"}), Document("bad", {"source": "s.txt"})],
            [_vec("ok"), [1.0, 2.0]],
        )


@pytest.mark.parametrize("metric", ["dot", "l2-squared"])
def test_other_metrics_rank_closest_first(make_store, metric):
    store = make_store(metric=metric)
    store.add_documents(
        [Document("near", {"source": "s"}), Document("far", {"source": "s"})],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    hits = store.similarity_search([1.0, 0.1], k=2)

    assert [d.content for d, _ in hits] == ["near", "far"]
    assert hits[0][1] > hits[1][1]


def test_dash_name_and_reopen_keeps_data(make_store):
    from ragfuse.retrievers.weaviate_store import weaviate_collection_name

    name = weaviate_collection_name(f"t-{uuid.uuid4().hex[:8]}-docs")
    first = make_store(name)
    _add(first, FRUIT)
    first.close()

    again = make_store(name)
    assert again.get_collection_stats()["count"] == 3


def test_close_twice_is_safe(store):
    store.close()
    store.close()
    assert store.client is None


def test_names_weaviate_cannot_tell_apart_are_refused(make_store):
    # "team-a" and "team_a" both become RAGFuse_team_a.
    from ragfuse.models import CollectionNameError
    from ragfuse.retrievers.weaviate_store import weaviate_collection_name

    tail = uuid.uuid4().hex[:8]
    dash, underscore = f"t-{tail}", f"t_{tail}"
    shared = weaviate_collection_name(dash)
    assert shared == weaviate_collection_name(underscore)
    _add(make_store(shared, made_for=dash), FRUIT)

    with pytest.raises(CollectionNameError, match=f"'{underscore}'.*'{dash}'"):
        make_store(shared, made_for=underscore)

    again = make_store(shared, made_for=dash)
    again.purge_all()
    with pytest.raises(CollectionNameError):
        make_store(shared, made_for=underscore)


def test_a_collection_without_a_recorded_name_keeps_opening(make_store):
    # Made by RAGFuse 1.0 or 1.1, or pinned with weaviate_class.
    old = make_store()

    assert make_store(old.collection_name, made_for="anything").get_collection_stats()["count"] == 0


def test_replacing_a_file_in_a_1_0_collection_leaves_similar_names_alone(make_store):
    # 1.0 indexed `source` by word, so a filter for "notes.txt" also finds "team notes.txt".
    from weaviate.classes.config import Configure, DataType, Property

    name = f"RAGFuse_t_{uuid.uuid4().hex[:12]}"
    client = connect(URL)
    try:
        client.collections.create(
            name,
            vector_config=Configure.Vectors.self_provided(),
            properties=[Property(name="text", data_type=DataType.TEXT), Property(name="source", data_type=DataType.TEXT)],
        )
    finally:
        client.close()
    store = make_store(name)
    _add(store, [Document(s, {"source": s}, doc_id=s) for s in ("notes.txt", "team notes.txt")])

    assert store.delete_source("notes.txt") == 1
    assert [d.content for d, _ in store.similarity_search(_vec("x"), k=5)] == ["team notes.txt"]


def test_replacing_a_file_with_more_chunks_than_one_query_returns(store, monkeypatch):
    from ragfuse.retrievers import weaviate_store as ws

    monkeypatch.setattr(ws, "_MAX_RESULTS", 5)
    monkeypatch.setattr(ws, "_DELETE_BATCH", 4)
    _add(store, [Document(f"c{i}", {"source": "big.txt"}, doc_id=f"c{i}") for i in range(12)])

    assert store.delete_source("big.txt", keep_ids={"c3"}) == 11
    assert store.get_collection_stats()["count"] == 1
