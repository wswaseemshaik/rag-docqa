"""CLI: python -m ragdocqa.cli ..."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .embedder import Embedder
from .pipeline import ask, ingest_path
from .store import VectorStore


app = typer.Typer(help="Small, auditable RAG for document question-answering.", no_args_is_help=True)
console = Console()


@app.command("ingest")
def cmd_ingest(
    path: Path = typer.Option(..., help="file or directory to ingest"),
    collection: str = typer.Option("default", help="ChromaDB collection name"),
    chunker: str = typer.Option("recursive", help="recursive | semantic | fixed"),
    target: int = typer.Option(500, help="target chunk size (chars)"),
    overlap: int = typer.Option(80, help="chunk overlap (chars)"),
):
    """Chunk, embed, and store documents."""
    counts = ingest_path(path, collection=collection, embedder=Embedder(),
                         store=VectorStore(), chunker=chunker,
                         target=target, overlap=overlap)
    t = Table("document", "chunks")
    for doc, n in counts.items():
        t.add_row(doc, str(n))
    console.print(t)
    console.print(f"[green]ingested[/green] into collection '{collection}' "
                  f"({sum(counts.values())} chunks total)")


@app.command("ask")
def cmd_ask(
    question: str = typer.Option(..., "-q", "--question"),
    collection: str = typer.Option("default"),
    k: int = typer.Option(4, help="chunks to retrieve"),
    model: str = typer.Option("gpt-4o-mini"),
    json_out: bool = typer.Option(False, "--json", help="raw JSON output"),
):
    """Ask a question against an ingested collection."""
    ans = ask(question=question, collection=collection, embedder=Embedder(),
              store=VectorStore(), k=k, model=model)

    if json_out:
        payload = {
            "answer": ans.answer,
            "citations": [asdict(c) for c in ans.citations],
            "unresolved_citations": ans.unresolved_citations,
            "retrieved": [asdict(c) for c in ans.retrieved],
        }
        console.print(json.dumps(payload, indent=2, default=str))
        return

    console.rule("[bold]answer[/bold]")
    console.print(ans.answer)

    console.rule("[bold]citations[/bold]")
    if not ans.citations:
        console.print("[yellow]no inline citations in the answer.[/yellow]")
    for c in ans.citations:
        console.print(f"  [{c.marker}] {c.doc}"
                      f"{f', p.{c.page}' if c.page is not None else ''}"
                      f"  (dist={c.distance:.3f})")

    if ans.unresolved_citations:
        console.print(f"[red]unresolved citations:[/red] {ans.unresolved_citations}")

    console.rule("[bold]retrieved[/bold]")
    for r in ans.retrieved:
        preview = (r.text[:120] + "…") if len(r.text) > 120 else r.text
        console.print(f"  [{r.rank}] dist={r.distance:.3f} {r.doc}"
                      f"{f', p.{r.page}' if r.page is not None else ''}")
        console.print(f"      {preview}", style="dim")


@app.command("list")
def cmd_list():
    """List collections."""
    for c in VectorStore().list_collections():
        console.print(f"  - {c}")


@app.command("delete")
def cmd_delete(name: str = typer.Argument(..., help="collection name")):
    """Delete a collection."""
    VectorStore().delete_collection(name)
    console.print(f"[green]deleted[/green] {name}")


if __name__ == "__main__":
    app()
