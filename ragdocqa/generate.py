"""
LLM generation with inline citation checking.

The prompt instructs the model to cite sources inline as [source:N] where N
is the rank of the chunk shown in the context. After generation we regex-pull
every [source:N] out and verify N is within the retrieved set. Unresolved
citations are returned in a separate field so the caller can decide what to do.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from tenacity import retry, stop_after_attempt, wait_exponential

from .store import StoredChunk


CITE_RE = re.compile(r"\[source:(\d+)\]")

SYSTEM_PROMPT = """You are a careful question-answerer.

Rules:
  1. Answer using ONLY the provided context.
  2. Cite every claim inline as [source:N] where N is the Source number.
  3. If the answer is not in the context, say so clearly ("the context does not say ...").
  4. Do not invent sources. Only use source numbers that appear below.
  5. Be concise. No preamble."""


def build_context(chunks: list[StoredChunk]) -> str:
    parts = []
    for c in chunks:
        header = f"[Source {c.rank}]"
        if c.doc:
            header += f" {c.doc}"
            if c.page is not None:
                header += f", p.{c.page}"
        parts.append(f"{header}\n{c.text.strip()}")
    return "\n\n".join(parts)


@dataclass
class Citation:
    marker: str                 # e.g. "source:1"
    doc: str = ""
    page: int | None = None
    distance: float = 0.0


@dataclass
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    unresolved_citations: list[str] = field(default_factory=list)
    retrieved: list[StoredChunk] = field(default_factory=list)
    model: str = ""


def _call_openai(model: str, system: str, user: str, max_tokens: int) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0, max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def _call_anthropic(model: str, system: str, user: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=model, system=system,
        messages=[{"role": "user", "content": user}],
        temperature=0.0, max_tokens=max_tokens,
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=8))
def _llm(model: str, system: str, user: str, max_tokens: int) -> str:
    low = model.lower()
    if low.startswith(("gpt-", "o1", "o3", "o4")):
        return _call_openai(model, system, user, max_tokens)
    if low.startswith("claude-"):
        return _call_anthropic(model, system, user, max_tokens)
    raise ValueError(
        f"can't infer provider from '{model}'. Prefix with 'openai:' or 'anthropic:'."
    )


def generate(*, question: str, retrieved: list[StoredChunk],
             model: str = "gpt-4o-mini", max_tokens: int = 600) -> Answer:
    context = build_context(retrieved)
    user = f"Context:\n\n{context}\n\nQuestion: {question}\n\nAnswer:"
    text = _llm(model, SYSTEM_PROMPT, user, max_tokens)

    # extract citations
    markers = CITE_RE.findall(text)
    citations: list[Citation] = []
    unresolved: list[str] = []
    rank_to_chunk = {c.rank: c for c in retrieved}
    seen = set()
    for rank_s in markers:
        if rank_s in seen:
            continue
        seen.add(rank_s)
        try:
            rank = int(rank_s)
        except ValueError:
            unresolved.append(f"source:{rank_s}")
            continue
        chunk = rank_to_chunk.get(rank)
        if chunk is None:
            unresolved.append(f"source:{rank_s}")
            continue
        citations.append(Citation(
            marker=f"source:{rank_s}", doc=chunk.doc, page=chunk.page, distance=chunk.distance,
        ))

    return Answer(answer=text, citations=citations, unresolved_citations=unresolved,
                  retrieved=retrieved, model=model)
