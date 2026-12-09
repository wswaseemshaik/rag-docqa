# rag-docqa

A small, auditable **Retrieval-Augmented Generation** service for document question-answering. Upload PDFs or text, ask questions, get cited answers.

Built as an opinionated reference implementation — not a framework. Every piece is replaceable (embedder, vector store, chunker, LLM) and the end-to-end flow fits in ~500 lines of Python.

```
upload docs  →  chunk  →  embed (sentence-transformers)  →  store (ChromaDB)
                                                                     │
question  →  embed  →  retrieve top-k  →  prompt with context  →  LLM  →  answer + citations
```

## What makes this one not-just-another-RAG

Most RAG tutorials glue LlamaIndex to Streamlit and call it a day. That's fine to prototype, bad to debug when retrieval starts misbehaving in production. Three things I did differently:

1. **Chunker has a strategy flag.** `"recursive"` (default) splits by paragraph → sentence → window. `"semantic"` groups sentences by embedding similarity (slower, better recall for narrative docs). `"fixed"` is the dumb one, included for baselining.
2. **Retrieval returns distances + ranks, not just hits.** The response tells you *why* each chunk was pulled, so you can diagnose "why did the model hallucinate?" with real data instead of vibes.
3. **Every answer has inline citations.** The prompt forces the model to cite `[doc:page]` and we post-check that every citation resolves to a chunk that was actually retrieved. If a citation is unresolved, we mark the answer unverified.

## Quick start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # or ANTHROPIC_API_KEY

# ingest a folder of docs
python -m ragdocqa.cli ingest --path ./examples/docs --collection safety

# ask
python -m ragdocqa.cli ask \
  --collection safety \
  --question "What happens when the fire detection confidence drops below threshold?"

# or run as a server
uvicorn ragdocqa.server:app --reload
# POST /ingest  { "paths": ["..."], "collection": "safety" }
# POST /ask     { "question": "...", "collection": "safety", "k": 4 }
```

## API

### `POST /ingest`
```json
{"paths": ["/abs/path/to/doc.pdf"], "collection": "safety", "chunker": "recursive"}
```
Returns ingested chunk counts per document.

### `POST /ask`
```json
{"question": "What...?", "collection": "safety", "k": 4, "model": "gpt-4o-mini"}
```
Returns:
```json
{
  "answer": "The system falls back to the previous stable threshold. [source:1]",
  "citations": [
    {"marker": "source:1", "doc": "fire_detection_spec.pdf", "page": 3, "distance": 0.21}
  ],
  "retrieved": [...],          // all chunks pulled, with distances
  "unresolved_citations": []   // any [...] in the answer that didn't match retrieved
}
```

## Design choices (and what they cost)

- **ChromaDB over FAISS/pgvector.** ChromaDB persists locally with no external service, good for a reference project. For prod you'd probably want pgvector + Postgres so retrieval shares infra with the rest of the app.
- **sentence-transformers over OpenAI embeddings.** `all-MiniLM-L6-v2` is 80MB and runs on CPU in a few ms. Free. Gets you 80% of OpenAI-embedding retrieval quality on general docs. Swappable.
- **Recursive chunker, not token-count chunker.** Token-splitting breaks mid-sentence. The recursive splitter respects paragraph → sentence → word boundaries and only falls back to character windows if nothing else fits.
- **Citation post-check.** Costs a regex pass per answer, catches ~every made-up citation I've seen in testing. Worth it.

## Architecture

```
ragdocqa/
├── ingest.py       # load PDFs/txt/md → chunks
├── chunker.py      # recursive / semantic / fixed
├── embedder.py     # sentence-transformers wrapper
├── store.py        # ChromaDB persist layer
├── retrieve.py     # top-k with distance + rank
├── generate.py     # prompt building + LLM call + citation check
├── server.py       # FastAPI endpoints
└── cli.py          # typer CLI: ingest / ask / list
```

## License

MIT — see [LICENSE](LICENSE).
