"""
End-to-end wiring: ingest a folder → chunk → embed → store, and query → retrieve → answer.

The CLI and the HTTP server both go through here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .chunker import Chunk, chunk_fixed, chunk_recursive, chunk_semantic
from .embedder import Embedder
from .generate import Answer, generate
from .ingest import load_path
from .retrieve import retrieve
from .store import VectorStore


def _chunk_id(c: Chunk) -> str:
    h = hashlib.sha1(
        f"{c.doc}:{c.page}:{c.start}:{c.end}:{c.text[:120]}".encode()
    ).hexdigest()[:20]
    return f"{c.doc}-{c.page or 0}-{h}"


def ingest_path(path: str | Path, *, collection: str, embedder: Embedder,
                store: VectorStore, chunker: str = "recursive",
                target: int = 500, overlap: int = 80) -> dict:
    """
    Walk `path` (file or dir), chunk, embed, upsert into the collection.

    Returns per-doc chunk counts.
    """
    docs = load_path(Path(path))
    counts: dict[str, int] = {}

    for doc_name, page, text in docs:
        if chunker == "recursive":
            chunks = chunk_recursive(text, doc=doc_name, page=page, target=target, overlap=overlap)
        elif chunker == "fixed":
            chunks = chunk_fixed(text, doc=doc_name, page=page, target=target, overlap=overlap)
        elif chunker == "semantic":
            chunks = chunk_semantic(text, doc=doc_name, page=page,
                                    embed_fn=lambda ss: __import__("numpy").array(embedder.embed(ss)),
                                    target=target)
        else:
            raise ValueError(f"unknown chunker '{chunker}'")

        if not chunks:
            continue

        ids = [_chunk_id(c) for c in chunks]
        texts = [c.text for c in chunks]
        metas = [{"doc": c.doc, "page": (c.page if c.page is not None else -1),
                  "start": c.start, "end": c.end} for c in chunks]
        vecs = embedder.embed(texts)
        store.upsert(collection, ids=ids, texts=texts, embeddings=vecs, metadatas=metas)
        counts[doc_name] = counts.get(doc_name, 0) + len(chunks)

    return counts


def ask(*, question: str, collection: str, embedder: Embedder, store: VectorStore,
        k: int = 4, model: str = "gpt-4o-mini") -> Answer:
    retrieved = retrieve(question=question, collection=collection, k=k,
                         embedder=embedder, store=store)
    return generate(question=question, retrieved=retrieved, model=model)
