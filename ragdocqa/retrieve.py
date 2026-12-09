"""Thin retrieval layer on top of the vector store."""

from __future__ import annotations

from .embedder import Embedder
from .store import StoredChunk, VectorStore


def retrieve(*, question: str, collection: str, k: int,
             embedder: Embedder, store: VectorStore) -> list[StoredChunk]:
    q_vec = embedder.embed([question])[0]
    return store.query(collection, embedding=q_vec, k=k)
