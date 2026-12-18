# ragfuse/llms/prompting.py
"""The prompt every API LLM provider sends: retrieved chunks with citations, then the question."""
from __future__ import annotations

from typing import List

from ..models import Document

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers the question ONLY using the provided context. "
    "If the context is insufficient, say you don't have enough information. "
    "Include brief citations like [Doc 1], [Doc 2] when relevant."
)


def context_message(query: str, context_documents: List[Document]) -> str:
    """The user message: numbered chunks (with their source) followed by the question."""
    blocks = []
    for i, doc in enumerate(context_documents, 1):
        source = doc.metadata.get("source") if doc.metadata else None
        header = f"[Doc {i}{f' — {source}' if source else ''}]"
        blocks.append(f"{header}\n{doc.content}")
    context_text = "\n\n".join(blocks).strip() or "No relevant context found."
    return f"Context:\n{context_text}\n\nQuestion: {query}"
