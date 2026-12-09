"""
Chunking strategies.

Three options, in order of what you should reach for:

  "recursive" (default)
     Split on paragraph boundaries first, then sentences, then fixed windows
     only as a last resort. Respects structure.

  "semantic"
     Walk sentences, group them while sentence embedding similarity with the
     current group's centroid stays above a threshold. Much slower (needs the
     embedder) but better recall on narrative text.

  "fixed"
     Dumb N-token window with M-token overlap. Here mostly as a baseline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
PARA_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    text: str
    start: int
    end: int
    doc: str
    page: int | None = None
    extra: dict = None


def chunk_recursive(text: str, *, doc: str, page: int | None = None,
                    target: int = 500, overlap: int = 80) -> list[Chunk]:
    """
    target / overlap are in characters (cheap proxy for tokens; roughly 4 chars ≈ 1 token).
    """
    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    cursor = 0

    paragraphs = PARA_SPLIT.split(text)
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # paragraph fits
        if len(para) <= target:
            start = text.find(para, cursor)
            chunks.append(Chunk(para, start, start + len(para), doc, page))
            cursor = start + len(para)
            continue

        # too big — split by sentences
        sents = SENT_SPLIT.split(para)
        buf = ""
        buf_start = text.find(para, cursor)
        pos = buf_start
        for s in sents:
            if len(buf) + len(s) + 1 <= target or not buf:
                buf = (buf + " " + s).strip() if buf else s
            else:
                chunks.append(Chunk(buf, pos, pos + len(buf), doc, page))
                # overlap by walking back
                pos = max(pos + len(buf) - overlap, 0)
                buf = s
        if buf:
            chunks.append(Chunk(buf, pos, pos + len(buf), doc, page))
        cursor = buf_start + len(para)

    # last-resort fixed window for any still-oversized chunks
    final: list[Chunk] = []
    for c in chunks:
        if len(c.text) <= target * 1.5:
            final.append(c)
            continue
        step = target - overlap
        for i in range(0, len(c.text), step):
            piece = c.text[i:i + target]
            if piece:
                final.append(Chunk(piece, c.start + i, c.start + i + len(piece), c.doc, c.page))
    return final


def chunk_fixed(text: str, *, doc: str, page: int | None = None,
                target: int = 500, overlap: int = 80) -> list[Chunk]:
    out: list[Chunk] = []
    step = max(target - overlap, 1)
    for i in range(0, len(text), step):
        piece = text[i:i + target]
        if piece.strip():
            out.append(Chunk(piece, i, i + len(piece), doc, page))
    return out


def chunk_semantic(text: str, *, doc: str, page: int | None = None,
                   embed_fn, target: int = 500, threshold: float = 0.6) -> list[Chunk]:
    """
    Sentence-level semantic grouping.

    Walk sentences; keep extending the current chunk as long as its embedding
    stays similar enough to the running centroid. Falls back to size cap `target`.
    """
    import numpy as np

    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    if not sents:
        return []
    vecs = embed_fn(sents)  # shape (N, D)

    chunks: list[Chunk] = []
    group = [0]
    centroid = vecs[0]

    def cos(a, b):
        na = a / (np.linalg.norm(a) + 1e-12)
        nb = b / (np.linalg.norm(b) + 1e-12)
        return float(np.dot(na, nb))

    for i in range(1, len(sents)):
        candidate = " ".join(sents[j] for j in group) + " " + sents[i]
        if cos(centroid, vecs[i]) >= threshold and len(candidate) <= target:
            group.append(i)
            centroid = (centroid * (len(group) - 1) + vecs[i]) / len(group)
        else:
            group_text = " ".join(sents[j] for j in group)
            start = text.find(sents[group[0]])
            chunks.append(Chunk(group_text, start, start + len(group_text), doc, page))
            group = [i]
            centroid = vecs[i]

    if group:
        group_text = " ".join(sents[j] for j in group)
        start = text.find(sents[group[0]])
        chunks.append(Chunk(group_text, start, start + len(group_text), doc, page))

    return chunks


STRATEGIES = {
    "recursive": chunk_recursive,
    "fixed": chunk_fixed,
    # semantic is special — needs embed_fn, resolved by caller
}
