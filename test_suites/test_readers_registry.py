from pathlib import Path
from app.ingestion.doc_loader import DocumentLoader

def test_readers_registry():
    loader = DocumentLoader()

    assert type(loader.get_reader(Path("test.pdf"))).__name__ == "PDFReader"
    assert type(loader.get_reader(Path("test.txt"))).__name__ == "TextReader"
    assert type(loader.get_reader(Path("test.md"))).__name__ == "MarkdownReader"
    assert type(loader.get_reader(Path("test.PDF"))).__name__ == "PDFReader"

    assert loader.get_reader(Path("a.pdf")) is not loader.get_reader(Path("b.pdf"))
