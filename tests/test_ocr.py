# tests/test_ocr.py
"""OCR for scanned PDF pages and image files."""
import importlib.util
import logging
import os
import sys

import pytest
from pypdf import PdfReader, PdfWriter

from ragfuse.config import RAGConfig
from ragfuse.models import Document, DocumentProcessingError
from ragfuse.pipeline import RAGPipeline
from ragfuse.utils import ocr as ocr_module
from ragfuse.utils.processors import ImageProcessor, PDFProcessor, TextProcessor


def _text_pdf_bytes(text: str) -> bytes:
    """A one-page PDF whose page has a real text layer."""
    content = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def _pdf(path, pages):
    """pages: a list of strings (a typed page with that text) or None (a page with no text layer)."""
    writer = PdfWriter()
    for page in pages:
        if page is None:
            writer.add_blank_page(612, 792)
        else:
            (path.parent / "_typed.pdf").write_bytes(_text_pdf_bytes(page))
            writer.add_page(PdfReader(str(path.parent / "_typed.pdf")).pages[0])
    with open(path, "wb") as f:
        writer.write(f)
    return path


class _FakeOCR:
    def __init__(self, image_text="text from the image", fail=False):
        self.image_text = image_text
        self.fail = fail
        self.runs = []
        self.images = []

    def read_pdf_pages(self, path, start, stop):
        self.runs.append((start, stop))
        if self.fail:
            raise RuntimeError("engine crashed")
        return "\n".join(f"scanned page {i}" for i in range(start, stop))

    def read_image(self, path):
        self.images.append(str(path))
        return self.image_text


def _content(docs):
    return "\n".join(d.content for d in docs)


# ---- scanned PDFs -----------------------------------------------------------


def test_pages_without_text_are_read_with_ocr(tmp_path):
    ocr = _FakeOCR()
    docs = PDFProcessor(1000, 0, ocr=ocr).process(_pdf(tmp_path / "scan.pdf", [None, None]))

    assert ocr.runs == [(0, 2)]  # one call for a run of scanned pages
    assert "scanned page 0" in _content(docs) and "scanned page 1" in _content(docs)


def test_typed_pages_skip_ocr_and_keep_page_order(tmp_path):
    ocr = _FakeOCR()
    pdf = _pdf(tmp_path / "mixed.pdf", ["Typed page one", None, None, "Typed page two", None])

    text = _content(PDFProcessor(1000, 0, ocr=ocr).process(pdf))

    assert ocr.runs == [(1, 3), (4, 5)]
    order = ["Typed page one", "scanned page 1", "scanned page 2", "Typed page two", "scanned page 4"]
    assert [text.index(t) for t in order] == sorted(text.index(t) for t in order)


def test_a_failed_ocr_run_is_named_and_the_typed_text_kept(tmp_path, caplog):
    pdf = _pdf(tmp_path / "mixed.pdf", ["Typed page one", None, None])

    with caplog.at_level(logging.WARNING):
        docs = PDFProcessor(1000, 0, ocr=_FakeOCR(fail=True)).process(pdf)

    assert _content(docs) == "Typed page one"
    assert "OCR failed on pages 2-3" in caplog.text and "engine crashed" in caplog.text


def test_without_ocr_scanned_pages_are_named_with_the_install(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        docs = PDFProcessor(1000, 0, ocr=None).process(_pdf(tmp_path / "scan.pdf", ["Typed page text", None, None]))

    assert _content(docs) == "Typed page text"
    assert "2 of 3 pages" in caplog.text
    assert 'pip install "ragfuse-ai[ocr]"' in caplog.text


# ---- images -----------------------------------------------------------------


def test_image_files_are_read_with_ocr(tmp_path):
    image = tmp_path / "note.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    ocr = _FakeOCR()

    docs = ImageProcessor(1000, 0, ocr=ocr).process(image)

    assert [d.content for d in docs] == ["text from the image"]
    assert docs[0].metadata == {"source": str(image), "chunk_index": 0}


def test_an_image_without_text_gives_no_chunks(tmp_path, caplog):
    image = tmp_path / "blank.jpg"
    image.write_bytes(b"\xff\xd8\xff")

    with caplog.at_level(logging.WARNING):
        assert ImageProcessor(1000, 0, ocr=_FakeOCR(image_text="")).process(image) == []
    assert "no text" in caplog.text


def test_an_image_without_the_ocr_extra_names_the_install(tmp_path):
    image = tmp_path / "note.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(DocumentProcessingError, match=r'note.png: .*pip install "ragfuse-ai\[ocr\]"') as exc:
        ImageProcessor(1000, 0, ocr=None).process(image)
    assert str(tmp_path) not in str(exc.value)  # the file name only, never the folder


def test_default_reader_is_none_without_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "docling", None)

    assert ocr_module.ocr_available() is False
    assert ocr_module.default_ocr() is None


def test_every_pipeline_shares_one_reader(monkeypatch):
    # The API builds a pipeline per request; the OCR models must load once, not per request.
    monkeypatch.setattr(ocr_module, "_installed", lambda module: True)
    monkeypatch.setattr(ocr_module, "_shared", None)

    first = ocr_module.default_ocr()

    assert isinstance(first, ocr_module.DoclingReader)
    assert ocr_module.default_ocr() is first


def test_the_pipeline_sends_images_to_ocr(tmp_path):
    image = tmp_path / "note.jpeg"
    image.write_bytes(b"\xff\xd8\xff")
    ocr = _FakeOCR()
    pipe = object.__new__(RAGPipeline)
    pipe.config = RAGConfig(llm={"provider": "ollama"})
    pipe.text_processor = TextProcessor(1000, 0)
    pipe.image_processor = ImageProcessor(1000, 0, ocr=ocr)

    docs = pipe._process_source(image)

    assert ocr.images == [str(image)]
    assert [d.content for d in docs] == ["text from the image"]


# ---- uploads ----------------------------------------------------------------


@pytest.mark.parametrize(
    "suffix,first_bytes,ok",
    [
        (".png", b"\x89PNG\r\n\x1a\n", True),
        (".jpg", b"\xff\xd8\xff\xe0\x00\x10JF", True),
        (".jpeg", b"\xff\xd8\xff\xe1", True),
        (".png", b"GIF89a..", False),
        (".jpg", b"\x89PNG\r\n\x1a\n", False),
    ],
)
def test_image_uploads_must_look_like_images(suffix, first_bytes, ok):
    pytest.importorskip("fastapi")
    from ragfuse.api import server

    assert server._is_signature_valid(suffix, first_bytes) is ok


# ---- the real engine (needs: pip install "ragfuse-ai[ocr]") -----------------

HAS_OCR = all(importlib.util.find_spec(m) for m in ("docling", "rapidocr", "onnxruntime"))
# CI sets RAGFUSE_TEST_OCR so a broken install fails these tests instead of skipping them.
needs_ocr = pytest.mark.skipif(
    not (HAS_OCR or os.environ.get("RAGFUSE_TEST_OCR")), reason='needs pip install "ragfuse-ai[ocr]"'
)


@pytest.fixture(scope="module")
def reader():
    return ocr_module.DoclingReader()


def _picture(path, fmt):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 360), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=56)
    draw.text((40, 60), "Invoice 4127 for Dana Hughes", fill="black", font=font)
    draw.text((40, 180), "Total due: 99 dollars by Friday", fill="black", font=font)
    img.save(path, fmt, **({"resolution": 150} if fmt == "PDF" else {}))
    return path


@needs_ocr
def test_docling_reads_a_png(tmp_path, reader):
    docs = ImageProcessor(1000, 0, ocr=reader).process(_picture(tmp_path / "note.png", "PNG"))

    assert "Invoice 4127 for Dana Hughes" in _content(docs)


@needs_ocr
def test_docling_reads_the_scanned_page_of_a_mixed_pdf(tmp_path, reader):
    scan = _picture(tmp_path / "scan.pdf", "PDF")
    assert PdfReader(str(scan)).pages[0].extract_text() == ""
    writer = PdfWriter()
    (tmp_path / "typed.pdf").write_bytes(_text_pdf_bytes("Typed cover page"))
    writer.add_page(PdfReader(str(tmp_path / "typed.pdf")).pages[0])
    writer.add_page(PdfReader(str(scan)).pages[0])
    with open(tmp_path / "mixed.pdf", "wb") as f:
        writer.write(f)

    text = _content(PDFProcessor(1000, 0, ocr=reader).process(tmp_path / "mixed.pdf"))

    assert "Typed cover page" in text and "Total due: 99 dollars by Friday" in text
    assert text.index("Typed cover page") < text.index("Total due")


@needs_ocr
def test_docling_finds_nothing_on_a_blank_image(tmp_path, reader):
    from PIL import Image

    Image.new("RGB", (400, 400), "white").save(tmp_path / "blank.png")

    assert reader.read_image(tmp_path / "blank.png") == ""


@needs_ocr
def test_loading_the_engine_prints_nothing(tmp_path, capfd):
    image = _picture(tmp_path / "note.png", "PNG")
    capfd.readouterr()

    ocr_module.DoclingReader().read_image(image)

    out, err = capfd.readouterr()
    assert "RapidOCR" not in out + err
