from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Union
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class ChunkedDocument:
    text: str
    metadata: Dict


class TextProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def from_text(self, text: str, source: str = "inline") -> List[ChunkedDocument]:
        chunks = self.splitter.split_text(text)
        return [
            ChunkedDocument(text=c, metadata={"source": source, "chunk_index": i})
            for i, c in enumerate(chunks)
        ]

    def from_file(self, path: Union[str, Path]) -> List[ChunkedDocument]:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        return self.from_text(text, source=str(path))


class PDFProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def from_file(self, path: Union[str, Path]) -> List[ChunkedDocument]:
        path = Path(path)
        reader = PdfReader(str(path))
        pages_text = []
        for i, page in enumerate(reader.pages):
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        full_text = "\n".join(pages_text)
        chunks = self.splitter.split_text(full_text)
        return [
            ChunkedDocument(
                text=c,
                metadata={"source": str(path), "page_range": None, "chunk_index": i},
            )
            for i, c in enumerate(chunks)
        ]
