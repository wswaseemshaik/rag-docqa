from ragdocqa.chunker import chunk_fixed, chunk_recursive


SAMPLE = """\
Section one covers the overview.

The default confidence threshold is 0.45. When tuning for a new site,
operators may raise this to 0.60 to reduce false positives at the cost of recall.
Below 0.30 the system is considered unstable and will refuse to start.

Debounce is 3 frames. Cooldown is 30 seconds.
"""


def test_recursive_respects_paragraphs():
    chunks = chunk_recursive(SAMPLE, doc="t.md", target=200, overlap=30)
    assert len(chunks) >= 2
    # every chunk is a substring of the original (up to normalization)
    joined = " ".join(c.text for c in chunks)
    assert "0.45" in joined
    assert "30 seconds" in joined


def test_recursive_handles_oversized_paragraph():
    long = "sentence one. " * 200
    chunks = chunk_recursive(long, doc="t.md", target=300, overlap=50)
    assert all(len(c.text) <= 450 for c in chunks)  # target*1.5 upper bound


def test_fixed_chunker():
    chunks = chunk_fixed("a" * 1000, doc="t.md", target=250, overlap=50)
    assert len(chunks) >= 4
    assert chunks[0].start == 0
    assert chunks[1].start == 200  # target - overlap


def test_empty_text():
    assert chunk_recursive("", doc="t.md") == []
    assert chunk_fixed("", doc="t.md") == []
