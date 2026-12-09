"""FastAPI service."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .embedder import Embedder
from .pipeline import ask, ingest_path
from .store import VectorStore


app = FastAPI(title="rag-docqa", version="0.1.0")
_embedder = Embedder()
_store = VectorStore()


class IngestRequest(BaseModel):
    paths: list[str] = Field(..., description="absolute paths to files or directories")
    collection: str = "default"
    chunker: str = "recursive"
    target: int = 500
    overlap: int = 80


class AskRequest(BaseModel):
    question: str
    collection: str = "default"
    k: int = 4
    model: str = "gpt-4o-mini"


@app.get("/health")
def health():
    return {"ok": True, "collections": _store.list_collections()}


@app.post("/ingest")
def ingest(req: IngestRequest):
    totals: dict[str, int] = {}
    for p in req.paths:
        path = Path(p)
        if not path.exists():
            raise HTTPException(status_code=400, detail=f"path not found: {p}")
        counts = ingest_path(path, collection=req.collection, embedder=_embedder,
                             store=_store, chunker=req.chunker,
                             target=req.target, overlap=req.overlap)
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
    return {"collection": req.collection, "ingested": totals}


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    answer = ask(question=req.question, collection=req.collection,
                 embedder=_embedder, store=_store, k=req.k, model=req.model)
    return {
        "answer": answer.answer,
        "citations": [asdict(c) for c in answer.citations],
        "unresolved_citations": answer.unresolved_citations,
        "retrieved": [asdict(c) for c in answer.retrieved],
        "model": answer.model,
    }


@app.delete("/collection/{name}")
def delete_collection(name: str):
    _store.delete_collection(name)
    return {"deleted": name}
