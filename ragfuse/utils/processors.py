# ragfuse/utils/processors.py
from __future__ import annotations
from typing import List, Dict, Any, Union
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..interfaces import DocumentProcessor
from ..models import Document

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


class TextProcessor(DocumentProcessor):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def process(self, source: Union[str, Path]) -> List[Document]:
        path = None
        text: str
        if isinstance(source, (str, Path)) and is_existing_file(source):
            path = Path(source)
            text = path.read_text(encoding="utf-8")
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
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def process(self, source: Union[str, Path]) -> List[Document]:
        path = Path(source)
        reader = PdfReader(str(path))
        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        full_text = "\n".join(pages_text)
        chunks = self.splitter.split_text(full_text)
        return [
            Document(
                content=c,
                metadata={"source": str(path), "page_range": None, "chunk_index": i},
            )
            for i, c in enumerate(chunks)
        ]

    def supports_format(self, fmt: str) -> bool:
        return fmt.lower() == "pdf"

class DocxProcessor:
    """
    Extract text from a .docx, then chunk like the others.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _read_docx_text(self, path: Path) -> str:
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
                full_text = self._read_docx_text(p)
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