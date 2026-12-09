from pathlib import Path

from ragdocqa.ingest import load_path


EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "docs"


def test_load_markdown_file():
    docs = load_path(EXAMPLES / "fire_detection_spec.md")
    assert len(docs) == 1
    name, page, text = docs[0]
    assert name == "fire_detection_spec.md"
    assert page is None
    assert "YOLOv8" in text


def test_load_directory():
    docs = load_path(EXAMPLES)
    names = {d[0] for d in docs}
    assert "fire_detection_spec.md" in names
    assert "annotation_guidelines.md" in names


def test_load_missing_raises(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        load_path(tmp_path / "does_not_exist")
