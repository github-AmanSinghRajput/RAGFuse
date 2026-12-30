# tests/test_office_files.py
"""Web pages, Markdown, slides and spreadsheets: what is read, and where it was found."""
import datetime
import types
import zipfile

import pytest
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from ragfuse.models import DocumentProcessingError, source_label
from ragfuse.pipeline import RAGPipeline
from ragfuse.utils.processors import HTMLProcessor, PowerPointProcessor, ExcelProcessor, TextProcessor, read_file

PAGE = """<!doctype html><html><head><title>Tab title</title><style>p {color: red}</style>
<script>track("visit")</script></head><body>
<nav><ul><li>Home</li><li>Shop</li></ul></nav>
<h1>Returns</h1>
<p>Send it back within <b>30 days</b>. See <a href="https://example.com/a?b=c">the form</a>.</p>
<ul><li>Keep the box</li><li>Keep the receipt</li></ul>
<table><tr><th>Item</th><th>Days</th></tr><tr><td>Kettle</td><td>30</td></tr></table>
<img src="data:image/png;base64,AAAA" alt="A kettle"><noscript>Turn on scripts</noscript>
<template>Not shown</template></body></html>"""


# ---- web pages ----------------------------------------------------------------------


def test_a_web_page_keeps_headings_lists_and_tables(tmp_path):
    path = tmp_path / "returns.html"
    path.write_text(PAGE, encoding="utf-8")

    assert read_file(path) == (
        "# Returns\n\nSend it back within **30 days**. See the form.\n\n"
        "- Keep the box\n- Keep the receipt\n\n"
        "| Item | Days |\n| --- | --- |\n| Kettle | 30 |"
    )


@pytest.mark.parametrize(
    "raw",
    [
        "<p>Größe 5 €</p>".encode("utf-8"),
        b"\xef\xbb\xbf" + "<p>Größe 5 €</p>".encode("utf-8"),
        "<meta charset='windows-1252'><p>Größe 5 €</p>".encode("cp1252"),
        "<p>Größe 5 €</p>".encode("utf-16"),
    ],
)
def test_a_web_page_is_read_in_its_own_encoding(tmp_path, raw):
    path = tmp_path / "a.htm"
    path.write_bytes(raw)

    assert read_file(path) == "Größe 5 €"


def test_words_with_underscores_and_stars_stay_as_written(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<p>Set RAGFUSE_LLM_MODEL and 2 * 3 * 4</p>", encoding="utf-8")

    assert read_file(path) == "Set RAGFUSE_LLM_MODEL and 2 * 3 * 4"


def test_code_on_a_web_page_keeps_its_lines(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<pre>for x in y:\n    print(x)</pre>", encoding="utf-8")

    assert "for x in y:\n    print(x)" in read_file(path)


def test_markdown_is_read_as_it_is(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\n*Words*\n", encoding="utf-8")

    assert read_file(path) == "# Title\n\n*Words*\n"


# ---- slides -------------------------------------------------------------------------


def _slides(path):
    deck = Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[5])
    first.shapes.title.text = "Boiler plan"
    lower = first.shapes.add_textbox(Inches(1), Inches(5), Inches(4), Inches(1))
    lower.text_frame.text = "Call before 6 pm"
    upper = first.shapes.add_textbox(Inches(1), Inches(2), Inches(4), Inches(1))
    upper.text_frame.text = "Service once a year"
    deck.slides.add_slide(deck.slide_layouts[6])  # an empty slide still counts
    third = deck.slides.add_slide(deck.slide_layouts[6])
    table = third.shapes.add_table(2, 2, Inches(1), Inches(1), Inches(4), Inches(1)).table
    for row, cells in enumerate([("Part", "Cover"), ("Fan", "5 years")]):
        for column, text in enumerate(cells):
            table.cell(row, column).text = text
    group = third.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1), Inches(4), Inches(4), Inches(1)).text_frame.text = "Inside a group"
    third.notes_slide.notes_text_frame.text = "Mention the receipt"
    deck.save(str(path))
    return path


def test_slides_are_read_from_top_to_bottom(tmp_path):
    assert read_file(_slides(tmp_path / "plan.pptx")) == (
        "## Boiler plan\n\nService once a year\n\nCall before 6 pm\n\n"
        "| Part | Cover |\n| --- | --- |\n| Fan | 5 years |\n\nInside a group\n\nNotes: Mention the receipt"
    )


def test_a_passage_knows_its_slide(tmp_path):
    docs = PowerPointProcessor(70, 0).process(_slides(tmp_path / "plan.pptx"))

    assert [d.metadata["page"] for d in docs if "receipt" in d.content or "Boiler" in d.content] == [1, 3]


# ---- spreadsheets -------------------------------------------------------------------


def _sheets(path):
    book = Workbook()
    parts = book.active
    parts.title = "Parts"
    parts.append(["Part", "Price", "Ends", "Discount", "In stock"])
    parts.append(["Fan", 41.5, datetime.datetime(2031, 3, 3), 0.25, True])
    parts.append([None, None, None, None, None])
    parts.append(["Pump | motor", 90.0, datetime.datetime(2031, 3, 3, 14, 30), 0.075, False])
    for row in (2, 4):
        parts.cell(row, 4).number_format = "0.0%"
    book.create_sheet("Empty")
    book.create_sheet("People").append(["J. Carter", "Line one\nLine two"])
    book.save(str(path))
    return path


def test_a_spreadsheet_is_one_table_for_each_sheet(tmp_path):
    assert read_file(_sheets(tmp_path / "parts.xlsx")) == (
        "## Parts\n\n"
        "| Part | Price | Ends | Discount | In stock |\n| --- | --- | --- | --- | --- |\n"
        "| Fan | 41.5 | 2031-03-03 | 25% | TRUE |\n"
        "| Pump \\| motor | 90 | 2031-03-03 14:30 | 7.5% | FALSE |\n\n"
        "## People\n\n| J. Carter | Line one Line two |\n| --- | --- |"
    )


def test_a_passage_knows_its_sheet(tmp_path):
    docs = ExcelProcessor(200, 0).process(_sheets(tmp_path / "parts.xlsx"))

    assert [d.metadata["page"] for d in docs if "Carter" in d.content or "Fan" in d.content] == [1, 3]


def test_every_passage_of_a_long_sheet_has_the_column_names(tmp_path):
    book = Workbook()
    book.active.append(["Part", "Price"])
    for number in range(40):
        book.active.append([f"Part number {number}", number])
    book.create_sheet("Next").append(["Name", "Town"])
    book.save(str(tmp_path / "a.xlsx"))

    docs = ExcelProcessor(200, 0).process(tmp_path / "a.xlsx")

    assert all(len(d.content) <= 200 for d in docs)
    long_sheet = [d.content for d in docs if d.metadata["page"] == 1]
    assert len(long_sheet) > 5
    assert all(text.startswith("## Sheet\n\n| Part | Price |\n| --- | --- |\n| Part number") for text in long_sheet)
    assert all(text.count("| Part | Price |") == 1 for text in long_sheet)
    assert [f"| {n} |" in "".join(long_sheet) for n in range(40)] == [True] * 40
    assert docs[-1].content == "## Next\n\n| Name | Town |\n| --- | --- |"


def test_column_names_longer_than_half_a_passage_are_not_repeated(tmp_path):
    book = Workbook()
    book.active.append(["A long column name " * 5])
    for number in range(40):
        book.active.append([f"Row number {number}"])
    book.save(str(tmp_path / "a.xlsx"))

    docs = ExcelProcessor(120, 0).process(tmp_path / "a.xlsx")

    assert sum("A long column name" in d.content for d in docs) == 1


def test_a_formula_without_a_saved_result_is_an_empty_cell(tmp_path):
    book = Workbook()
    book.active.append(["Name", "Sum"])
    book.active.append(["Total", "=1+1"])
    book.save(str(tmp_path / "a.xlsx"))

    assert "| Total |  |" in read_file(tmp_path / "a.xlsx")


def test_a_wide_empty_area_is_left_out(tmp_path):
    book = Workbook()
    book.active["C3"] = "Only this"
    book.active["Z90"].number_format = "0%"  # a format and no value
    book.save(str(tmp_path / "a.xlsx"))

    assert read_file(tmp_path / "a.xlsx") == "## Sheet\n\n| Only this |\n| --- |"


# ---- together -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "metadata, label",
    [
        ({"source": "plan.pptx", "page": 3}, "plan.pptx, slide 3"),
        ({"source": "Plan.PPTX", "page": 3, "last_page": 4}, "Plan.PPTX, slides 3-4"),
        ({"source": "parts.xlsx", "page": 2}, "parts.xlsx, sheet 2"),
        ({"source": "a.pdf", "page": 2}, "a.pdf, page 2"),
    ],
)
def test_the_label_uses_the_right_word(metadata, label):
    assert source_label(metadata) == label


def test_the_pipeline_picks_the_reader_by_file_type(tmp_path):
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe.text_processor = TextProcessor(1000, 0)
    pipe.html_processor = HTMLProcessor(1000, 0)
    pipe.powerpoint_processor = PowerPointProcessor(1000, 0)
    pipe.excel_processor = ExcelProcessor(1000, 0)
    (tmp_path / "a.HTML").write_text("<p>From the web</p>", encoding="utf-8")

    assert [d.content for d in pipe._process_source(tmp_path / "a.HTML")] == ["From the web"]
    assert "Boiler plan" in pipe._process_source(_slides(tmp_path / "a.pptx"))[0].content
    assert "Carter" in pipe._process_source(_sheets(tmp_path / "a.xlsx"))[1].content


@pytest.mark.parametrize("name", ["old.xls", "broken.xlsx", "broken.pptx", "broken.docx", "broken.pdf"])
def test_ingest_names_a_file_it_cannot_read(tmp_path, name):
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe.config = types.SimpleNamespace(processing=types.SimpleNamespace(chunk_size=1000, chunk_overlap=0))
    pipe._make_processors()
    (tmp_path / name).write_bytes(b"\xd0\xcf\x11\xe0 not a file it knows")

    with pytest.raises(DocumentProcessingError, match=name):
        pipe._process_source(tmp_path / name)


# ---- uploads ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix, first_bytes, ok",
    [(".pptx", b"PK\x03\x04", True), (".xlsx", b"PK\x03\x04", True), (".xlsx", b"\xd0\xcf\x11\xe0", False)],
)
def test_office_uploads_must_look_like_office_files(suffix, first_bytes, ok):
    pytest.importorskip("fastapi")
    from ragfuse.api import server

    assert server._is_signature_valid(suffix, first_bytes) is ok


def test_the_server_takes_every_type_that_needs_no_extra():
    from ragfuse.config import APIConfig

    assert APIConfig().allowed_upload_extensions == [
        ".txt", ".md", ".pdf", ".docx", ".html", ".htm", ".pptx", ".xlsx"
    ]


def test_an_upload_that_unpacks_to_far_more_than_its_size_is_refused(monkeypatch, tmp_path):
    testclient = pytest.importorskip("fastapi.testclient")
    from ragfuse.api import server
    from ragfuse.config import RAGConfig

    monkeypatch.setattr(server, "_load_config", lambda *a, **k: RAGConfig(llm={"provider": "ollama"}, api={"max_upload_size_mb": 1}))
    bomb = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("xl/worksheets/sheet1.xml", b" " * (101 * 1024 * 1024))
    assert bomb.stat().st_size < 1024 * 1024

    response = testclient.TestClient(server.app).post("/ingest", files={"files": ("a.xlsx", bomb.read_bytes())})

    assert response.status_code == 413
    assert "unpacks" in response.json()["detail"]


def test_an_upload_it_cannot_read_is_a_400_with_the_users_file_name(monkeypatch):
    testclient = pytest.importorskip("fastapi.testclient")
    from ragfuse.api import server
    from ragfuse.config import RAGConfig

    class _Pipe(RAGPipeline):
        def __init__(self, cfg):
            self.config = cfg
            self._make_processors()

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(server, "RAGPipeline", _Pipe)
    monkeypatch.setattr(server, "_load_config", lambda *a, **k: RAGConfig(llm={"provider": "ollama"}))

    response = testclient.TestClient(server.app).post("/ingest", files={"files": ("My parts.xlsx", b"PK\x03\x04 no")})

    assert response.status_code == 400
    assert "My parts.xlsx" in response.json()["detail"] and "tmp" not in response.json()["detail"]
