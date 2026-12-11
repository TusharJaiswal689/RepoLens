from pathlib import Path
from enum import Enum

from app.core.config import MAX_FILE_SIZE
from app.services.file_handling.readers_registry import READERS

class FileErrorCode(Enum):
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    NOT_REGULAR_FILE = "NOT_REGULAR_FILE"
    FILE_NOT_READABLE = "FILE_NOT_READABLE"
    EMPTY_FILE = "EMPTY_FILE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_EXTENSION = "UNSUPPORTED_EXTENSION"
    INVALID_FILE_CONTENT = "INVALID_FILE_CONTENT"

class FileValidationError(Exception):
    def __init__(self, code: FileErrorCode, message: str):
        self.code = code
        self.message = message
        super().__init__(message)

class FileValidation:

    def is_pdf(self, path: Path) -> bool:
        with path.open("rb") as file:
            header = file.read(5)
            return header == b"%PDF-"

    def is_txt(self, path: Path) -> bool:
        try:
            with path.open("r", encoding="utf-8") as file:
                while block := file.read(4096):
                    if "\x00" in block:
                        return False
        except UnicodeDecodeError:
            return False

        return True
        
    def validate_file(self, file_path: str | Path) -> Path:
        path = Path(file_path)

        try:

            if not path.exists():
                raise FileValidationError(code=FileErrorCode.FILE_NOT_FOUND, message=f"File does not exist: {path}")

            if not path.is_file():
                raise FileValidationError(FileErrorCode.NOT_REGULAR_FILE, f"Path is not a regular file: {path}")
            
            ext = path.suffix.lower()
            if ext not in READERS:
                raise FileValidationError(FileErrorCode.UNSUPPORTED_EXTENSION, f"Unsupported file extension: {ext}")

            file_size = path.stat().st_size

            if file_size == 0:
                raise FileValidationError(FileErrorCode.EMPTY_FILE, f"File is empty: {path}")
            if file_size > MAX_FILE_SIZE:
                raise FileValidationError(FileErrorCode.FILE_TOO_LARGE, f"File exceeds maximum allowed size: {path}")
            
            if ext == ".pdf":
                if not self.is_pdf(path):
                    raise FileValidationError(FileErrorCode.INVALID_FILE_CONTENT, f"Invalid PDF signature: {path}")

            elif ext in {".txt", ".md"}:
                if self.is_pdf(path) or not self.is_txt(path):
                    raise FileValidationError(FileErrorCode.INVALID_FILE_CONTENT, f"File does not contain acceptable UTF-8 text: {path}")
                
        except PermissionError as e:
            raise FileValidationError(FileErrorCode.FILE_NOT_READABLE, f"File is not readable: {path}") from e

        return path

if __name__=="__main__":
    validator = FileValidation()
    try:
        path = validator.validate_file("app/data/OOPs_revision.txt")
        print(f"Validation successfull: {path}")
    except FileValidationError as e:
        print(f"Error Code: {e.code.value}")
        print(f"Message: {e.message}")
