# ragfuse/rerankers/huggingface.py
"""
A cross-encoder that runs on your machine, through sentence-transformers.

It reads the question and a passage together, so it judges the match better than
comparing two embeddings can. The model downloads from Hugging Face on first use.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List

from ..interfaces import Reranker
from ..models import Document, RerankerError

# Shared, so a model loads once per process and not once per pipeline (the API
# server builds a pipeline for every request). The lock also keeps scoring to one
# call at a time: the tokenizers are not safe to share between threads.
_loaded: Dict[str, Any] = {}
_lock = threading.Lock()


class HuggingFaceReranker(Reranker):
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def _model(self) -> Any:
        if self.model_name not in _loaded:
            from sentence_transformers import CrossEncoder

            try:
                _loaded[self.model_name] = CrossEncoder(self.model_name)
            except Exception as e:
                raise RerankerError(
                    f"Could not load the reranking model {self.model_name}: {e}. "
                    "Check RAGFUSE_RERANK_MODEL, and the network connection the first time it is used."
                ) from e
        return _loaded[self.model_name]

    def score(self, query: str, documents: List[Document]) -> List[float]:
        with _lock:
            scores = self._model().predict([(query, d.content) for d in documents], show_progress_bar=False)
        return [float(s) for s in scores]
