from pathlib import Path

import pytest

from app.services.file_handling.file_validation import (
    FileValidation,
    FileValidationError,
    FileErrorCode,
)


@pytest.fixture
def validator():
    return FileValidation()


def test_valid_pdf(validator):
    assert validator.validate_file("app/data/90DayGym.pdf").is_file()


def test_valid_text(validator):
    assert validator.validate_file("app/data/test.txt").is_file()


@pytest.mark.parametrize(
    ("filename", "content", "code"),
    [
        ("empty.txt", b"", FileErrorCode.EMPTY_FILE),
        ("large.txt", b"x" * (50 * 1024 * 1024 + 1), FileErrorCode.FILE_TOO_LARGE),
        ("unsupported.docx", b"text", FileErrorCode.UNSUPPORTED_EXTENSION),
        ("corrupt.pdf", b"not-a-pdf", FileErrorCode.INVALID_FILE_CONTENT),
        ("binary.txt", b"text\x00binary", FileErrorCode.INVALID_FILE_CONTENT),
    ],
)
def test_invalid_files(validator, tmp_path, filename, content, code):
    path = tmp_path / filename
    path.write_bytes(content)

    with pytest.raises(FileValidationError) as error:
        validator.validate_file(path)

    assert error.value.code is code


def test_missing_file(validator, tmp_path):
    with pytest.raises(FileValidationError) as error:
        validator.validate_file(tmp_path / "missing.pdf")

    assert error.value.code is FileErrorCode.FILE_NOT_FOUND
