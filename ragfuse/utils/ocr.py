# ragfuse/utils/ocr.py
"""
OCR for scanned PDF pages and image files: the optional `ocr` extra.

Docling (the IBM document converter) reads the page: a layout model finds
the text blocks, headings and tables in reading order, and RapidOCR on ONNX
Runtime reads the words. Everything installs with pip, with no system binary
such as Tesseract. Docling downloads its models from Hugging Face the first
time it runs (about 1 GB) and reuses them after that, offline too.
"""
from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Protocol, Tuple, Union

OCR_INSTALL = 'pip install "ragfuse-ai[ocr]"'
OCR_MODULES = ("docling", "rapidocr", "onnxruntime")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class Block:
    """One paragraph, heading or table: its characters in the text, and where it is on paper."""

    start: int
    end: int
    page: int  # counted from 1
    # Left, top, right and bottom, as fractions of the page's width and height.
    box: Optional[Tuple[float, float, float, float]] = None


class OCRText(str):
    """Text that knows where it was read. Works as a plain string everywhere else."""

    blocks: List[Block]

    def __new__(cls, text: str, blocks: Iterable[Block] = ()) -> "OCRText":
        self = super().__new__(cls, text)
        self.blocks = list(blocks)
        return self


class OCRReader(Protocol):
    """Return an `OCRText` to record pages and spots, or a plain string without them."""

    def read_pdf_pages(self, path: Union[str, Path], start: int, stop: int) -> str:
        """Text of the PDF's pages start..stop-1 (counted from 0)."""

    def read_image(self, path: Union[str, Path]) -> str: ...


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def ocr_available() -> bool:
    return all(_installed(m) for m in OCR_MODULES)


_shared: Optional["DoclingReader"] = None
_shared_lock = threading.Lock()


def default_ocr() -> Optional["DoclingReader"]:
    """The process-wide reader if the `ocr` extra is installed, else None.

    Shared so its models load once per process, not once per pipeline (the
    API server builds a pipeline for every request). Nothing loads until the
    first scanned page or image.
    """
    global _shared
    if not ocr_available():
        return None
    with _shared_lock:
        if _shared is None:
            _shared = DoclingReader()
        return _shared


def _blocks(document: Any, text: str) -> List[Block]:
    """Where each of the document's blocks is in its exported `text` and on its page."""
    from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams

    serializer = MarkdownDocSerializer(doc=document, params=MarkdownParams(image_placeholder=""))
    blocks: List[Block] = []
    position = 0
    for item, _level in document.iterate_items():
        written = serializer.serialize(item=item).text.strip()
        start = text.find(written, position) if written else -1
        if start < 0:
            continue
        position = start + len(written)
        for place in item.prov:  # more than one if it runs over a page break
            size = document.pages[place.page_no].size
            box = place.bbox.to_top_left_origin(size.height)
            shares = (box.l / size.width, box.t / size.height, box.r / size.width, box.b / size.height)
            inside = tuple(round(min(max(share, 0.0), 1.0), 4) for share in shares)
            blocks.append(Block(start, position, place.page_no, inside))
    return blocks


class DoclingReader:
    """Reads scanned pages and images with Docling, one document at a time."""

    def __init__(self) -> None:
        self._converter: Any = None
        # One conversion at a time: it bounds memory, and Docling's converter
        # is not documented as safe to share across threads.
        self._lock = threading.Lock()

    def _convert(self, path: Union[str, Path], **kwargs: Any) -> OCRText:
        with self._lock:
            if self._converter is None:
                self._converter = self._build()
            document = self._converter.convert(str(path), **kwargs).document
            # Pictures without text would otherwise leave "<!-- image -->" in the chunks.
            text = document.export_to_markdown(image_placeholder="").strip()
            return OCRText(text, _blocks(document, text))

    @staticmethod
    def _build() -> Any:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

        # Only pages without a text layer reach Docling, so OCR the whole page.
        options = PdfPipelineOptions(do_ocr=True, ocr_options=RapidOcrOptions(mode=OcrMode.FULL_PAGE))
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
            },
        )

    def read_pdf_pages(self, path: Union[str, Path], start: int, stop: int) -> OCRText:
        return self._convert(path, page_range=(start + 1, stop))

    def read_image(self, path: Union[str, Path]) -> OCRText:
        return self._convert(path)
