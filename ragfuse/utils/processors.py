# ragfuse/utils/processors.py
from __future__ import annotations
import json
import logging
from dataclasses import replace
from typing import List, Dict, Any, Tuple, Union
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..interfaces import DocumentProcessor
from ..models import Document, DocumentProcessingError
from .ocr import IMAGE_SUFFIXES, OCR_INSTALL, Block, OCRText, default_ocr

logger = logging.getLogger(__name__)
# Default for the `ocr` argument: use OCR if the `ocr` extra is installed.
AUTO = object()

try:
    from docx import Document as _DocxDocument
    _HAS_DOCX = True
except Exception:
    _HAS_DOCX = False


def is_existing_file(source: Union[str, Path]) -> bool:
    """True only for a path to a real file. Long inline text is not a path:
    asking the OS about it raises "file name too long" on Python < 3.13."""
    try:
        return Path(source).is_file()
    except (OSError, ValueError):
        return False


_NUMBERED = 0x10000  # the first of the 2**20 characters that stand in for the text below


def _split(splitter: RecursiveCharacterTextSplitter, text: str) -> List[Tuple[str, int, int]]:
    """
    The passages of splitter.split_text(text), each with its start and end in `text`.

    Looking a passage up in the text could find an earlier copy of a repeated sentence.
    So the splitter gets a text with the same spaces and line breaks, whose other
    characters are numbered: the first one of a passage says where it starts.
    """
    numbered = "".join(c if c.isspace() else chr(_NUMBERED + i % 2**20) for i, c in enumerate(text))
    passages = []
    start = 0
    for piece in splitter.split_text(numbered):
        start += (ord(piece[0]) - _NUMBERED - start) % 2**20
        passages.append((text[start:start + len(piece)], start, start + len(piece)))
    return passages


def _place(blocks: List[Block], start: int, end: int) -> Dict[str, Any]:
    """Metadata for text[start:end]: the page or pages it is on and, for scans, its boxes there."""
    inside = [block for block in blocks if block.start < end and block.end > start]
    if not inside:
        return {}
    pages = [block.page for block in inside]
    place: Dict[str, Any] = {"page": min(pages)}
    if max(pages) > min(pages):
        place["last_page"] = max(pages)
    spots = [{"page": block.page, "box": list(block.box)} for block in inside if block.box]
    if spots:
        place["spots"] = json.dumps(spots)  # as text: every vector store can keep it
    return place


class TextProcessor(DocumentProcessor):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def read(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def process(self, source: Union[str, Path]) -> List[Document]:
        path = None
        text: str
        if isinstance(source, (str, Path)) and is_existing_file(source):
            path = Path(source)
            text = self.read(path)
            src = str(path)
        else:
            # treat as inline text
            text = str(source)
            src = "inline"

        chunks = self.splitter.split_text(text)
        return [
            Document(content=c, metadata={"source": src, "chunk_index": i})
            for i, c in enumerate(chunks)
        ]

    def supports_format(self, fmt: str) -> bool:
        return fmt.lower() in {"txt", "text"}

class PDFProcessor(DocumentProcessor):
    """Text from each page's text layer; pages without one (scans) are read with OCR when available."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, ocr: Any = AUTO):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        self.ocr = default_ocr() if ocr is AUTO else ocr

    def read(self, path: Path) -> OCRText:
        """The text of the whole file, with the page of each part."""
        reader = PdfReader(str(path))
        typed = []
        for page in reader.pages:
            try:
                typed.append(page.extract_text() or "")
            except Exception:
                typed.append("")
        # Runs of pages with no text layer, as (start, stop) page indexes.
        scanned = []
        for index, text in enumerate(typed):
            if not text.strip():
                if scanned and scanned[-1][1] == index:
                    scanned[-1] = (scanned[-1][0], index + 1)
                else:
                    scanned.append((index, index + 1))
        if scanned and self.ocr is None:
            logger.warning(
                "%s: %d of %d pages have no text layer (scanned?) and were skipped. "
                "To read them, install OCR: %s",
                path, sum(stop - start for start, stop in scanned), len(typed), OCR_INSTALL,
            )
            scanned = []
        # Each page's text, and which pages it covers: one page, or a run read together.
        parts = {index: (text, [Block(0, len(text), index + 1)]) for index, text in enumerate(typed) if text.strip()}
        for start, stop in scanned:
            try:
                text = self.ocr.read_pdf_pages(path, start, stop)
            except Exception as e:
                logger.warning("%s: OCR failed on pages %d-%d: %s", path, start + 1, stop, e)
                continue
            if text.strip():
                run = [Block(0, len(text), page) for page in {start + 1, stop}]  # all that plain text tells
                parts[start] = (text, getattr(text, "blocks", None) or run)
        full_text = ""
        blocks: List[Block] = []
        for _, (text, places) in sorted(parts.items()):
            if full_text:
                full_text += "\n"
            offset = len(full_text)
            blocks += [replace(block, start=block.start + offset, end=block.end + offset) for block in places]
            full_text += text
        return OCRText(full_text, blocks)

    def process(self, source: Union[str, Path]) -> List[Document]:
        path = Path(source)
        text = self.read(path)
        return [
            Document(content=c, metadata={"source": str(path), "chunk_index": i, **_place(text.blocks, start, end)})
            for i, (c, start, end) in enumerate(_split(self.splitter, text))
        ]

    def supports_format(self, fmt: str) -> bool:
        return fmt.lower() == "pdf"

class ImageProcessor(DocumentProcessor):
    """Text from a PNG or JPEG image, read with OCR (needs the `ocr` extra)."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, ocr: Any = AUTO):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        self.ocr = default_ocr() if ocr is AUTO else ocr

    def read(self, path: Path) -> str:
        if self.ocr is None:
            raise DocumentProcessingError(f"{path.name}: reading images needs OCR. Install it with: {OCR_INSTALL}")
        return self.ocr.read_image(path)

    def process(self, source: Union[str, Path]) -> List[Document]:
        path = Path(source)
        text = self.read(path)
        if not text.strip():
            logger.warning("%s: OCR found no text in this image.", path)
            return []
        blocks = getattr(text, "blocks", [])
        docs = []
        for i, (c, start, end) in enumerate(_split(self.splitter, text)):
            place = _place(blocks, start, end)
            place.pop("page", None)  # an image has no page number
            docs.append(Document(content=c, metadata={"source": str(path), "chunk_index": i, **place}))
        return docs

    def supports_format(self, fmt: str) -> bool:
        return "." + fmt.lower().lstrip(".") in IMAGE_SUFFIXES


class DocxProcessor:
    """
    Extract text from a .docx, then chunk like the others.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def read(self, path: Path) -> str:
        if not _HAS_DOCX:
            raise RuntimeError(
                "python-docx is not installed. Reinstall RAGFuse with: pip install ragfuse-ai"
            )
        doc = _DocxDocument(str(path))
        # paragraphs + tables (basic pass)
        parts: List[str] = [p.text for p in doc.paragraphs if p.text]
        # optional: read tables text (simple join)
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells if cell.text))
        return "\n".join(parts).strip()

    def process(self, path_or_text: Union[str, Path]) -> List[Document]:
        """
        If given a filesystem path, detect .docx and read it.
        If given a raw string (not a file), treat it as plain text.
        """
        # If it's a real file path and endswith .docx, parse; else fallback to text.
        if isinstance(path_or_text, (str, Path)):
            p = Path(path_or_text)
            if is_existing_file(p) and p.suffix.lower() == ".docx":
                full_text = self.read(p)
                source = str(p)
            else:
                full_text = str(path_or_text)
                source = None
        else:
            full_text = str(path_or_text)
            source = None

        if not full_text:
            return []

        # chunk
        chunks: List[Document] = []
        start = 0
        idx = 0
        while start < len(full_text):
            end = min(start + self.chunk_size, len(full_text))
            chunk_text = full_text[start:end]
            meta: Dict[str, Any] = {"source": source} if source else {}
            meta["chunk_index"] = idx
            chunks.append(Document(content=chunk_text, metadata=meta, source=source))
            idx += 1
            if end == len(full_text):
                break
            start = max(0, end - self.chunk_overlap)

        return chunks


def read_file(path: Union[str, Path], ocr: Any = AUTO) -> str:
    """
    The text of a PDF, Word, image or text file, as RAGFuse stores it but in one piece.
    Needs no database, LLM or key. Scans and images are read with the `ocr` extra.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    processor: Any
    if suffix == ".pdf":
        processor = PDFProcessor(ocr=ocr)
    elif suffix == ".docx":
        processor = DocxProcessor()
    elif suffix in IMAGE_SUFFIXES:
        processor = ImageProcessor(ocr=ocr)
    else:
        processor = TextProcessor()
    try:
        return processor.read(path)
    except DocumentProcessingError:
        raise
    except Exception as exc:  # the library for each file type has errors of its own
        raise DocumentProcessingError(f"{path.name}: this file could not be read ({exc})") from exc
