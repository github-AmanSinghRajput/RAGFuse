# tests/test_places.py
"""Where a passage came from: its page, and on scans the boxes it was read from."""
import json

import pytest

from ragfuse.llms.prompting import context_message
from ragfuse.models import Document, source_label
from ragfuse.utils.ocr import Block, OCRText
from ragfuse.utils.processors import ImageProcessor, PDFProcessor
from tests.test_ocr import _FakeOCR, _pdf, _picture, needs_ocr, reader  # noqa: F401 (reader is a fixture)

TOP = (0.1, 0.1, 0.9, 0.2)
MIDDLE = (0.1, 0.4, 0.9, 0.6)


def _read(*blocks):
    """OCR text made of (text, page, box) blocks, one paragraph each."""
    text, found = "", []
    for content, page, box in blocks:
        text += "\n\n" if text else ""
        found.append(Block(len(text), len(text) + len(content), page, box))
        text += content
    return OCRText(text, found)


class _LayoutOCR(_FakeOCR):
    def __init__(self, text):
        super().__init__(image_text=text)

    def read_pdf_pages(self, path, start, stop):
        return self.image_text


def _places(docs):
    return [(d.content, d.metadata.get("page"), d.metadata.get("last_page")) for d in docs]


# ---- pages ------------------------------------------------------------------


def test_each_passage_knows_its_page(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", ["First page here", "Second page here"])

    assert _places(PDFProcessor(20, 0, ocr=None).process(pdf)) == [
        ("First page here", 1, None),
        ("Second page here", 2, None),
    ]


def test_a_passage_across_two_pages_has_a_first_and_a_last(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", ["One", "Two", "Three"])

    assert _places(PDFProcessor(1000, 0, ocr=None).process(pdf)) == [("One\nTwo\nThree", 1, 3)]


def test_an_unread_page_still_counts(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", [None, "Typed on page two"])

    assert _places(PDFProcessor(1000, 0, ocr=None).process(pdf)) == [("Typed on page two", 2, None)]


def test_the_same_words_on_two_pages_keep_their_own_page(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", ["Terms apply", "Terms apply", "Terms apply"])

    assert [page for _, page, _ in _places(PDFProcessor(12, 0, ocr=None).process(pdf))] == [1, 2, 3]


def test_overlapping_passages_keep_the_right_page(tmp_path):
    pages = [f"Page {n} " + " ".join(f"w{n}x{i}" for i in range(30)) for n in range(1, 5)]
    docs = PDFProcessor(60, 25, ocr=None).process(_pdf(tmp_path / "a.pdf", pages))

    assert len(docs) > 8
    for doc in docs:
        real = {int(word[1]) for word in doc.content.split() if word.startswith("w") and "x" in word}
        named = range(doc.metadata["page"], doc.metadata.get("last_page", doc.metadata["page"]) + 1)
        assert real <= set(named)


def test_typed_pages_have_no_spots(tmp_path):
    docs = PDFProcessor(1000, 0, ocr=None).process(_pdf(tmp_path / "a.pdf", ["Typed"]))

    assert set(docs[0].metadata) == {"source", "chunk_index", "page"}


# ---- spots on scans ---------------------------------------------------------


def test_a_scanned_passage_knows_its_page_and_spot(tmp_path):
    ocr = _LayoutOCR(_read(("Heating cover", 2, TOP), ("Pump and fan, 5 years", 3, MIDDLE)))
    docs = PDFProcessor(22, 0, ocr=ocr).process(_pdf(tmp_path / "a.pdf", ["Typed cover page", None, None]))

    assert _places(docs) == [
        ("Typed cover page", 1, None),
        ("Heating cover", 2, None),
        ("Pump and fan, 5 years", 3, None),
    ]
    assert "spots" not in docs[0].metadata
    assert json.loads(docs[1].metadata["spots"]) == [{"page": 2, "box": list(TOP)}]
    assert json.loads(docs[2].metadata["spots"]) == [{"page": 3, "box": list(MIDDLE)}]


def test_a_passage_from_two_blocks_has_both_spots(tmp_path):
    ocr = _LayoutOCR(_read(("Heating cover", 1, TOP), ("Pump and fan", 1, MIDDLE)))
    [doc] = PDFProcessor(1000, 0, ocr=ocr).process(_pdf(tmp_path / "a.pdf", [None]))

    assert [spot["box"] for spot in json.loads(doc.metadata["spots"])] == [list(TOP), list(MIDDLE)]


def test_a_reader_that_returns_plain_text_still_gives_the_pages(tmp_path):
    docs = PDFProcessor(1000, 0, ocr=_FakeOCR()).process(_pdf(tmp_path / "a.pdf", ["Typed page", None, None]))

    assert _places(docs) == [("Typed page\nscanned page 1\nscanned page 2", 1, 3)]
    assert "spots" not in docs[0].metadata


def test_an_image_has_spots_and_no_page_number(tmp_path):
    [doc] = ImageProcessor(1000, 0, ocr=_LayoutOCR(_read(("Receipt", 1, TOP)))).process(tmp_path / "a.png")

    assert "page" not in doc.metadata
    assert json.loads(doc.metadata["spots"]) == [{"page": 1, "box": list(TOP)}]


@needs_ocr
def test_docling_gives_the_spot_of_the_words(tmp_path, reader):  # noqa: F811
    [doc] = PDFProcessor(1000, 0, ocr=reader).process(_picture(tmp_path / "scan.pdf", "PDF"))
    spots = json.loads(doc.metadata["spots"])

    assert doc.metadata["page"] == 1 and spots
    for spot in spots:
        left, top, right, bottom = spot["box"]
        assert spot["page"] == 1 and 0 <= left < right <= 1 and 0 <= top < bottom <= 1
    # The picture's text is in its upper part, so counting from the bottom would show here.
    assert min(spot["box"][1] for spot in spots) < 0.5


@needs_ocr
def test_every_kind_of_block_is_found_in_the_text():
    from docling_core.types.doc import BoundingBox, CoordOrigin, DoclingDocument, ProvenanceItem, Size, TableCell, TableData
    from docling_core.types.doc.labels import DocItemLabel

    from ragfuse.utils.ocr import _blocks

    doc = DoclingDocument(name="t")
    doc.add_page(1, Size(width=200, height=100))
    doc.add_page(2, Size(width=200, height=100))

    def at(page, bottom, top):  # PDFs count from the bottom of the page
        box = BoundingBox(l=20, r=180, t=top, b=bottom, coord_origin=CoordOrigin.BOTTOMLEFT)
        return ProvenanceItem(page_no=page, bbox=box, charspan=(0, 0))

    doc.add_heading("Cover & price_list", prov=at(1, 80, 90))
    doc.add_text(DocItemLabel.TEXT, "Terms apply", prov=at(1, 60, 70))
    group = doc.add_list_group()
    doc.add_list_item("Terms apply", parent=group, prov=at(1, 40, 50))
    doc.add_list_item("a < b", parent=group, prov=at(1, 30, 40))
    cells = [
        TableCell(text=text, start_row_offset_idx=row, end_row_offset_idx=row + 1, start_col_offset_idx=0, end_col_offset_idx=1)
        for row, text in enumerate(["Part", "Pump"])
    ]
    table = doc.add_table(TableData(table_cells=cells, num_rows=2, num_cols=1), prov=at(1, 0, 20))
    table.prov.append(at(2, 90, 100))  # the table goes on at the top of page 2
    doc.add_text(DocItemLabel.TEXT, "Terms apply", prov=at(2, 60, 70))
    text = doc.export_to_markdown(image_placeholder="").strip()

    blocks = _blocks(doc, text)

    assert [(b.page, b.box[1], b.box[3]) for b in blocks] == [
        (1, 0.1, 0.2), (1, 0.3, 0.4), (1, 0.5, 0.6), (1, 0.6, 0.7), (1, 0.8, 1.0), (2, 0.0, 0.1), (2, 0.3, 0.4)
    ]
    written = [text[b.start:b.end] for b in blocks]
    assert "Cover" in written[0] and "b" in written[3] and "Pump" in written[4]
    assert written[1] == written[6] == "Terms apply" and "Terms apply" in written[2]
    assert [b.start for b in blocks] == sorted(b.start for b in blocks)


def test_repeated_text_in_a_long_document_is_not_mistaken_for_its_copy(tmp_path):
    from ragfuse.utils.processors import _split

    text = "Terms apply. " * 100_000  # longer than the characters there are to number it with
    pieces = _split(PDFProcessor(1000, 200, ocr=None).splitter, text)

    assert pieces[0][1] == 0 and pieces[-1][2] == len(text.rstrip())
    assert all(0 < later[1] - earlier[1] <= 1000 for earlier, later in zip(pieces, pieces[1:]))


def test_a_passage_is_always_the_text_at_its_place():
    import random

    from ragfuse.utils.processors import _split

    random.seed(4)
    words = ["a", "aa", "terms", "terms apply", "\n", "\n\n", "  ", "| 5 years |", "x" * 40]
    for size, overlap in ((20, 0), (30, 12), (60, 25)):
        splitter = PDFProcessor(size, overlap, ocr=None).splitter
        for _ in range(60):
            text = " ".join(random.choices(words, k=60))
            pieces = _split(splitter, text)
            starts = [start for _, start, _ in pieces]
            assert [content for content, _, _ in pieces] == splitter.split_text(text)
            assert [text[start:end] for _, start, end in pieces] == splitter.split_text(text)
            assert starts == sorted(starts)
            # Nothing but spaces is left between two passages, and nothing is left at the end.
            ends = [0] + [end for _, _, end in pieces]
            assert all(not text[end:start].strip() for end, start in zip(ends, starts + [len(text)]))


# ---- showing it -------------------------------------------------------------


@pytest.mark.parametrize("metadata, label", [
    ({"source": "a.pdf", "page": 2}, "a.pdf, page 2"),
    ({"source": "a.pdf", "page": 2, "last_page": 3}, "a.pdf, pages 2-3"),
    ({"source": "a.pdf", "page": 2.0}, "a.pdf, page 2"),  # Pinecone returns every number as a float
    ({"source": "a.txt"}, "a.txt"),
    ({"source": "a.txt", "page": "intro"}, "a.txt"),  # a field of the user's own
    ({"page": 2}, None),
    ({}, None),
    (None, None),
])
def test_source_label(metadata, label):
    assert source_label(metadata) == label


def test_the_llm_sees_the_page():
    message = context_message("q", [Document("Five years", {"source": "a.pdf", "page": 2})])

    assert "[Doc 1 — a.pdf, page 2]\nFive years" in message


def test_ask_prints_the_page(monkeypatch):
    from typer.testing import CliRunner

    from ragfuse import cli
    from ragfuse.models import RAGResponse

    sources = [Document("d", {"source": "a.pdf", "page": 2}), Document("d", {"source": "b.txt"}), Document("d", {})]

    class Pipeline:
        def __init__(self, cfg): ...
        def __enter__(self): return self
        def __exit__(self, *exc): ...
        def ask_stream(self, question, **kwargs): return iter([RAGResponse(answer="ok", sources=sources)])

    monkeypatch.setattr(cli, "RAGPipeline", Pipeline)
    monkeypatch.setattr(cli, "build_config", lambda *a: None)

    assert CliRunner().invoke(cli.app, ["ask", "q"]).output.endswith(
        "Sources:\n  [1] a.pdf, page 2\n  [2] b.txt\n  [3] None\n"
    )


def test_the_api_keeps_sources_and_adds_the_places():
    pytest.importorskip("fastapi")
    from ragfuse.api.server import _answer_body
    from ragfuse.models import RAGResponse

    spots = [{"page": 2, "box": list(TOP)}]
    body = _answer_body(RAGResponse(answer="ok", sources=[
        Document("d", {"source": "a.pdf", "page": 2.0, "last_page": 3.0, "spots": json.dumps(spots)}),
        Document("d", {"source": "b.txt", "chunk_index": 0}),
        Document("d", {"source": "c.txt", "page": "intro", "spots": "not ours"}),
    ]))

    assert body == {
        "answer": "ok",
        "sources": ["a.pdf", "b.txt", "c.txt"],
        "passages": [
            {"source": "a.pdf", "page": 2, "last_page": 3, "spots": spots},
            {"source": "b.txt"},
            {"source": "c.txt"},
        ],
    }
    assert [type(body["passages"][0][key]) for key in ("page", "last_page")] == [int, int]
