"""Load documents (txt, md, pdf) into (doc, page, text) tuples."""

from __future__ import annotations

from pathlib import Path


def load_file(path: Path) -> list[tuple[str, int | None, str]]:
    """
    Returns a list of (doc_name, page_or_none, text).
    For PDFs, one tuple per page (page 1-indexed). For txt/md, one tuple total.
    """
    suffix = path.suffix.lower()
    name = path.name

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ImportError("pypdf is required to read PDFs. pip install pypdf.") from e
        reader = PdfReader(str(path))
        out = []
        for i, pg in enumerate(reader.pages, start=1):
            txt = (pg.extract_text() or "").strip()
            if txt:
                out.append((name, i, txt))
        return out

    if suffix in (".txt", ".md", ".rst", ""):
        txt = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(name, None, txt)] if txt else []

    raise ValueError(f"unsupported file type: {suffix} ({path})")


def load_path(path: Path) -> list[tuple[str, int | None, str]]:
    """Expand path into (doc, page, text) tuples. Accepts a file or a directory."""
    path = Path(path)
    if path.is_file():
        return load_file(path)
    if path.is_dir():
        out = []
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".pdf", ".txt", ".md", ".rst"):
                out.extend(load_file(p))
        return out
    raise FileNotFoundError(path)
