"""
Embedding wrapper.

sentence-transformers is the default. Lazy-loaded so importing the module
without the heavy ML deps installed won't fail (tests that don't exercise
embedding can still pass).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def _load_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _model_lazy(self):
        if self._model is None:
            self._model = _load_model(self.model_name)
        return self._model

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        m = self._model_lazy()
        vecs = m.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.tolist()

    @property
    def dim(self) -> int:
        return self._model_lazy().get_sentence_embedding_dimension()
