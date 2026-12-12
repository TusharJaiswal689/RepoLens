from pathlib import Path

import pytest

from app.services.ingestion.doc_loader import DocumentLoader
from app.services.file_handling.parsing_errors import (
    DocumentParsingError,
    ParsingErrorCode,
)


@pytest.mark.parametrize(
    "filename",
    ["corrupt.pdf", "encrypted.pdf", "blank.pdf"],
)
def test_pdf_fixture_parsing_behaviour(fixture_storage_dir, filename):
    path = fixture_storage_dir / filename
    loader = DocumentLoader()

    try:
        documents = loader.load_documents(path, original_filename=filename)
    except DocumentParsingError as error:
        assert error.code in (
            ParsingErrorCode.CORRUPT_DOCUMENT,
            ParsingErrorCode.ENCRYPTED_DOCUMENT,
        )
    else:
        assert isinstance(documents, list)


@pytest.mark.parametrize(
    ("filename", "usable_text"),
    [
        ("empty.txt", False),
        ("whitespace.txt", False),
    ],
)
def test_text_fixture_usable_content(fixture_storage_dir, filename, usable_text):
    path = fixture_storage_dir / filename
    loader = DocumentLoader()
    documents = loader.load_documents(path, original_filename=filename)

    assert documents
    assert bool(documents[0].text.strip()) is usable_text
