from pathlib import Path

from app.services.file_handling.file_validation import (
    FileValidation,
    FileValidationError,
)


validator = FileValidation()

for path in sorted([*Path("app/data").iterdir(), *Path("misc/storage").iterdir()]):
    if not path.is_file():
        continue

    try:
        validated = validator.validate_file(path)
        print(f"{path.name}: VALID")
    except FileValidationError as error:
        print(f"{path.name}: INVALID [{error.code.value}] - {error.message}")
