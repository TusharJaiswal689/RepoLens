from enum import Enum

class ParsingErrorCode(Enum):
    CORRUPT_DOCUMENT = "CORRUPT_DOCUMENT"
    ENCRYPTED_DOCUMENT = "ENCRYPTED_DOCUMENT"


class DocumentParsingError(Exception):

    def __init__(self, code: ParsingErrorCode, message: str):
        self.code = code
        self.message = message
        super().__init__(message)
