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
from pathlib import Path
from typing import Any, Optional, Protocol, Union

OCR_INSTALL = 'pip install "ragfuse-ai[ocr]"'
OCR_MODULES = ("docling", "rapidocr", "onnxruntime")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


class OCRReader(Protocol):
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


class DoclingReader:
    """Reads scanned pages and images with Docling, one document at a time."""

    def __init__(self) -> None:
        self._converter: Any = None
        # One conversion at a time: it bounds memory, and Docling's converter
        # is not documented as safe to share across threads.
        self._lock = threading.Lock()

    def _convert(self, path: Union[str, Path], **kwargs: Any) -> str:
        with self._lock:
            if self._converter is None:
                self._converter = self._build()
            result = self._converter.convert(str(path), **kwargs)
            # Pictures without text would otherwise leave "<!-- image -->" in the chunks.
            return result.document.export_to_markdown(image_placeholder="").strip()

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

    def read_pdf_pages(self, path: Union[str, Path], start: int, stop: int) -> str:
        return self._convert(path, page_range=(start + 1, stop))

    def read_image(self, path: Union[str, Path]) -> str:
        return self._convert(path)
