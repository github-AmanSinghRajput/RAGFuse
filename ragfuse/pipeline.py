from __future__ import annotations

import logging
import os
import time
import uuid
from collections import Counter
from functools import cached_property, partial
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Union
from tqdm import tqdm
from .config import RAGConfig
from .filters import normalize
from .interfaces import LLMProvider
from .models import Document, LLMResponse, RAGResponse, ConfigurationError
from .providers.registry import (
    create_embedding_provider,
    create_vector_store,
    create_reranker,
    create_llm_provider,
)
from .utils.ocr import IMAGE_SUFFIXES, default_ocr
from .utils.processors import (
    HTML_SUFFIXES,
    DocxProcessor,
    ExcelProcessor,
    HTMLProcessor,
    ImageProcessor,
    PDFProcessor,
    PowerPointProcessor,
    TextProcessor,
    is_existing_file,
    naming_the_file,
)

logger = logging.getLogger(__name__)

# Namespace for chunk IDs: the same source and text always give the same ID.
CHUNK_ID_NAMESPACE = uuid.UUID("5d0f6c1e-2a4b-4f8e-9c3d-7b1a0e6f2d48")
# How many passages the reranker judges for each one it keeps.
RERANK_POOL = 4


def path_spellings(path: Union[str, Path]) -> List[str]:
    """
    The ways one file's path may have been typed: as it is now, as a full path, and
    from the folder RAGFuse runs in. The full path without links comes last.
    """
    typed = Path(path)
    full = typed.parent.resolve() / typed.name
    names = [str(typed), os.path.abspath(typed)]
    try:
        names.append(str(full.relative_to(Path.cwd().resolve())))
    except ValueError:  # the file is outside that folder
        pass
    return [*names, str(full)]


def assign_chunk_ids(docs: List[Document]) -> None:
    """
    Give every chunk without a doc_id a stable ID, so ingesting a file again
    overwrites its chunks instead of storing them twice.

    The ID is a UUID made from the chunk's source, its text, and how many times
    that same text already appeared in the source (so repeated passages are all
    kept). Editing one part of a file leaves the other chunks' IDs unchanged.
    """
    seen: Counter = Counter()
    for doc in docs:
        if doc.doc_id:
            continue
        source = str((doc.metadata or {}).get("source") or doc.source or "")
        key = (source, doc.content)
        doc.doc_id = str(uuid.uuid5(CHUNK_ID_NAMESPACE, f"{source}\x00{seen[key]}\x00{doc.content}"))
        seen[key] += 1


class RAGPipeline:
    """
    Provider-agnostic RAG pipeline driven by RAGConfig and provider registry.
    """

    def __init__(self, config: Optional[RAGConfig] = None, **config_overrides):
        # Allow overrides as dict (used by notebooks/scripts)
        if config and config_overrides:
            # If both provided, keep config's sections (copied, so each still knows which
            # settings the user chose and providers keep their own defaults for the rest)
            # and replace the sections given as overrides.
            base = {name: getattr(config, name).model_copy(deep=True) for name in type(config).model_fields}
            base.update(config_overrides)
            self.config = RAGConfig(**base)
        elif config:
            self.config = config
        else:
            # No config supplied; build from overrides/env only
            dict_cfg = config_overrides if config_overrides else None
            self.config = RAGConfig.from_sources(dict_config=dict_cfg)

        # Providers
        self.embedding_provider = create_embedding_provider(self.config)
        self.vector_store = create_vector_store(self.config, self.embedding_provider)
        self.reranker = create_reranker(self.config)  # its model loads on first use

        self._make_processors()

    def _make_processors(self) -> None:
        proc_cfg = self.config.processing
        self.text_processor = TextProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap)
        ocr = default_ocr()  # one reader for PDFs and images; its engine loads on first use
        self.pdf_processor = PDFProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap, ocr=ocr)
        self.docx_processor = DocxProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap)
        self.image_processor = ImageProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap, ocr=ocr)
        self.html_processor = HTMLProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap)
        self.powerpoint_processor = PowerPointProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap)
        self.excel_processor = ExcelProcessor(proc_cfg.chunk_size, proc_cfg.chunk_overlap)

    @cached_property
    def llm(self) -> LLMProvider:
        """Made when the first question is asked: reading and searching need no LLM and no key."""
        return create_llm_provider(self.config)

    # ------------- Ingestion -------------

    def _process_source(self, src: Union[str, Path]) -> List[Document]:
        if is_existing_file(src):
            p = Path(src)
            suffix = p.suffix.lower()
            with naming_the_file(p):
                if suffix == ".pdf":
                    return self.pdf_processor.process(p)
                elif suffix == ".docx":
                    return self.docx_processor.process(p)
                elif suffix in IMAGE_SUFFIXES:
                    return self.image_processor.process(p)
                elif suffix in HTML_SUFFIXES:
                    return self.html_processor.process(p)
                elif suffix == ".pptx":
                    return self.powerpoint_processor.process(p)
                elif suffix == ".xlsx":
                    return self.excel_processor.process(p)
                return self.text_processor.process(p)  # Markdown, plain text and anything else
        # treat as inline text
        return self.text_processor.process(str(src))

    def add_documents(
        self,
        documents: List[Union[str, Path]],
        source_names: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a list of paths or raw text strings. A file that was ingested
        before is replaced: passages no longer in it are deleted.
        `source_names` maps a path to the name to record as its source, e.g. the
        original file name of an upload saved under a temporary path.
        Returns a small report dict (counts, timings).
        """
        t0 = time.time()
        chunked_docs: List[Document] = []
        current_ids: Dict[str, Set[str]] = {}  # for each file's name, the chunks it has now
        names_used: Dict[str, str] = {}  # one name per file, even if this call spells it two ways

        # 1) Process sources (files or inline text)
        for src in tqdm(documents, desc="Processing files"):
            docs = self._process_source(src)
            name = (source_names or {}).get(str(src))
            other_names: List[str] = []
            if not name and is_existing_file(src):
                other_names = path_spellings(src)
                name = names_used.setdefault(other_names[-1], other_names[0])
            if name:
                for d in docs:
                    d.metadata["source"] = name
                    if d.source is not None:
                        d.source = name
            assign_chunk_ids(docs)  # per source, so the same file twice gives the same IDs
            chunked_docs.extend(docs)
            if name and not docs and Path(src).suffix.lower() in {".pdf", *IMAGE_SUFFIXES}:
                # More likely an unreadable scan than an emptied file, so delete nothing.
                logger.warning("%s: no text could be read. Passages stored from it earlier were kept.", name)
            elif name:
                for known_as in {name, *other_names}:
                    current_ids.setdefault(known_as, set()).update(d.doc_id for d in docs if d.doc_id)

        # The same file (or text) listed twice gives the same chunk IDs, and stores
        # such as Chroma refuse a write that repeats an ID, so send each chunk once.
        unique: Dict[str, Document] = {}
        for d in chunked_docs:
            unique.setdefault(d.doc_id or f"no-id-{id(d)}", d)
        chunked_docs = list(unique.values())

        # 2) Embed in batches
        texts = [d.content for d in chunked_docs]
        all_embeddings: List[List[float]] = []
        bs = max(1, getattr(self.config.embeddings, "batch_size", 32))
        for i in tqdm(range(0, len(texts), bs), desc="Embedding chunks"):
            batch = texts[i : i + bs]
            all_embeddings.extend(self.embedding_provider.embed_documents(batch))
    
        # 3) Store in batches
        for i in tqdm(range(0, len(chunked_docs), bs), desc="Storing chunks"):
            batch_docs = chunked_docs[i : i + bs]
            batch_embeds = all_embeddings[i : i + len(batch_docs)]
            self.vector_store.add_documents(batch_docs, batch_embeds)

        # 4) Drop passages that are no longer in their file. After storing, so a failure
        # above loses nothing and the file never disappears from searches in between.
        delete_source = getattr(self.vector_store, "delete_source", None)
        removed = 0
        if callable(delete_source):
            for known_as, ids in current_ids.items():
                removed += delete_source(known_as, keep_ids=ids)

        return {
            "documents_ingested": len(documents) if chunked_docs else 0,
            "chunks_indexed": len(chunked_docs),
            "chunks_removed": removed,
            "elapsed_sec": round(time.time() - t0, 3),
        }

    # ------------- Querying -------------

    def get_similar_documents(
        self,
        query: str,
        k: Optional[int] = None,
        *,
        hybrid: bool = False,
        alpha: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> List[Document]:
        """
        Retrieve the chunks closest to `query`.

        Hybrid search (keywords plus meaning) runs when `hybrid` is True or an
        `alpha` is given: 0 = keywords only, 1 = meaning only, default from
        `vector_store.hybrid_alpha`, or 0.5. Stores without hybrid search
        (Chroma, Pinecone, Qdrant) run a normal vector search instead.

        With `rerank`, the search brings back more passages than asked for and
        the reranking model keeps the best `k`, best first. None follows the
        `rerank.enabled` setting.
        """
        if alpha is not None and not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
        where = normalize(filters)
        k = int(k or self.config.processing.max_documents_per_query)
        if rerank is None:
            rerank = self.config.rerank.enabled
        q_emb = self.embedding_provider.embed_query(query)

        search: Dict[str, Any] = {
            "query_embedding": q_emb,
            "k": k * RERANK_POOL if rerank else k,
            "filters": where,
        }
        if (hybrid or alpha is not None) and getattr(self.vector_store, "supports_hybrid", False):
            search["query_text"] = query
            if alpha is None:
                alpha = self.config.vector_store.hybrid_alpha
            if alpha is None:
                alpha = self.config.vector_store.weaviate_hybrid_alpha
            search["alpha"] = float(alpha)
        results = self.vector_store.similarity_search(**search)
        docs = [doc for (doc, _) in results]
        if rerank and docs:
            scores = self.reranker.score(query, docs)
            best = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
            docs = [doc for (_, doc) in best[:k]]
        return docs

    def ask(
        self,
        question: str,
        *,
        system_prompt: Optional[str] = None,
        k: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        streaming: bool = False,
        extra_llm_params: Optional[Dict[str, Any]] = None,
        hybrid: bool = False,
        alpha: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> RAGResponse:
        t0 = time.time()
        llm = self.llm  # before the search, so a missing key costs no time
        k = k or self.config.processing.max_documents_per_query
        retrieved = self.get_similar_documents(
            question, k=k, hybrid=hybrid, alpha=alpha, filters=filters, rerank=rerank
        )
        llm_resp = llm.generate_response(
            question,
            retrieved,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=streaming,
            extra_params=extra_llm_params,
        )
        return self._to_response(llm_resp, retrieved, t0)

    def ask_stream(
        self,
        question: str,
        *,
        system_prompt: Optional[str] = None,
        k: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_llm_params: Optional[Dict[str, Any]] = None,
        hybrid: bool = False,
        alpha: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> Iterator[Union[str, RAGResponse]]:
        """
        Like `ask`, with the answer as it is written: first its text in pieces
        (`str`), and last the `RAGResponse` that `ask` would have returned.

        The search runs right away, so a missing key, a wrong filter or a database that
        is down raises here. An LLM error is raised while reading, maybe after some pieces.
        """
        t0 = time.time()
        llm = self.llm  # before the search, so a missing key costs no time
        k = k or self.config.processing.max_documents_per_query
        retrieved = self.get_similar_documents(
            question, k=k, hybrid=hybrid, alpha=alpha, filters=filters, rerank=rerank
        )
        # An LLM object that isn't an LLMProvider answers in one piece.
        stream = getattr(llm, "stream_response", None) or partial(LLMProvider.stream_response, llm)
        items = stream(
            question,
            retrieved,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_params=extra_llm_params,
        )
        return self._read_stream(items, retrieved, t0)

    def _read_stream(
        self, items: Iterator[Union[str, LLMResponse]], retrieved: List[Document], t0: float
    ) -> Iterator[Union[str, RAGResponse]]:
        try:
            for item in items:
                yield self._to_response(item, retrieved, t0) if isinstance(item, LLMResponse) else item
        finally:  # a reader that stops early must not leave the LLM writing (and billing)
            close = getattr(items, "close", None)
            if callable(close):
                close()

    def _to_response(self, llm_resp: LLMResponse, retrieved: List[Document], t0: float) -> RAGResponse:
        return RAGResponse(
            answer=llm_resp.text,
            sources=retrieved,
            confidence_score=0.0,
            processing_time=round(time.time() - t0, 3),
            metadata={"llm_model": llm_resp.model_name, "provider": self.config.llm.provider},
        )

    # ------------- Lifecycle -------------

    def close(self) -> None:
        """Close the vector store's network connections (Weaviate holds a gRPC channel)."""
        close = getattr(self.vector_store, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "RAGPipeline":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def delete_by_ids(self, ids: List[str]) -> None:
        self.vector_store.delete_documents(ids)

    def purge_vector_store(self) -> None:
        # Store-specific optional hooks
        if hasattr(self.vector_store, "purge_all"):
            self.vector_store.purge_all()  # Weaviate
            return
        # Pinecone: delete namespace if implemented in your PineconeStore
        if hasattr(self.vector_store, "purge_namespace"):
            self.vector_store.purge_namespace()  # Pinecone
            return
        # Chroma: clear collection if supported
        if hasattr(self.vector_store, "clear"):
            self.vector_store.clear()
            return
        raise RuntimeError("Purge is not implemented for this vector store.")
    
