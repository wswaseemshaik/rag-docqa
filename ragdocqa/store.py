"""ChromaDB persistence wrapper, kept thin."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_DIR = Path.home() / ".ragdocqa" / "chroma"


@dataclass
class StoredChunk:
    id: str
    text: str
    doc: str
    page: int | None
    distance: float = 0.0
    rank: int = 0
    extra: dict = field(default_factory=dict)


class VectorStore:
    """Thin wrapper over chromadb.PersistentClient."""

    def __init__(self, persist_dir: str | Path = DEFAULT_DIR):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    def _client_lazy(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def collection(self, name: str):
        return self._client_lazy().get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, collection: str, *, ids: list[str], texts: list[str],
               embeddings: list[list[float]], metadatas: list[dict]) -> None:
        col = self.collection(collection)
        col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def query(self, collection: str, embedding: list[float], k: int = 4) -> list[StoredChunk]:
        col = self.collection(collection)
        res = col.query(query_embeddings=[embedding], n_results=k,
                        include=["documents", "metadatas", "distances"])
        out: list[StoredChunk] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for i, (cid, text, meta, d) in enumerate(zip(ids, docs, metas, dists), start=1):
            out.append(StoredChunk(
                id=cid, text=text, doc=meta.get("doc", ""),
                page=meta.get("page"), distance=float(d), rank=i,
                extra={k: v for k, v in meta.items() if k not in ("doc", "page")},
            ))
        return out

    def list_collections(self) -> list[str]:
        return [c.name for c in self._client_lazy().list_collections()]

    def delete_collection(self, name: str) -> None:
        self._client_lazy().delete_collection(name)
