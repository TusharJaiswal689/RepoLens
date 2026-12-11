from pathlib import Path

import pytest

from app.services.ingestion.doc_loader import DocumentLoader


@pytest.mark.parametrize(
    ("filename", "reader_name"),
    [
        ("test.pdf", "StructuredPDFReader"),
        ("test.PDF", "StructuredPDFReader"),
        ("test.txt", "TextReader"),
        ("test.md", "TextReader"),
    ],
)
def test_reader_registry(filename, reader_name):
    loader = DocumentLoader()

    reader = loader.get_reader(Path(filename))

    assert type(reader).__name__ == reader_name


def test_reader_instances_are_not_shared():
    loader = DocumentLoader()

    assert loader.get_reader(Path("a.pdf")) is not loader.get_reader(Path("b.pdf"))


def test_unsupported_extension_is_rejected():
    loader = DocumentLoader()

    with pytest.raises(KeyError):
        loader.get_reader(Path("test.docx"))
