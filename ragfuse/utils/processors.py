# ragfuse/utils/processors.py
from __future__ import annotations
from typing import List, Union
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..interfaces import DocumentProcessor
from ..models import Document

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
        if isinstance(source, (str, Path)) and Path(source).exists():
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
