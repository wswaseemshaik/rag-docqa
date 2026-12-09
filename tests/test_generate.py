from ragdocqa.generate import CITE_RE, build_context
from ragdocqa.store import StoredChunk


def _mk(rank, doc="a.md", page=1, text="hello world"):
    return StoredChunk(id=f"id{rank}", text=text, doc=doc, page=page, distance=0.1, rank=rank)


def test_citation_regex_pulls_markers():
    txt = "Some claim [source:1] and another [source:3]."
    assert CITE_RE.findall(txt) == ["1", "3"]


def test_build_context_formats_source_headers():
    ctx = build_context([_mk(1, doc="a.md", page=2, text="apples"),
                         _mk(2, doc="b.md", page=None, text="bananas")])
    assert "[Source 1] a.md, p.2" in ctx
    assert "apples" in ctx
    assert "[Source 2] b.md" in ctx
    assert "p." not in ctx.split("[Source 2]")[1].split("\n")[0]  # no page on 2
