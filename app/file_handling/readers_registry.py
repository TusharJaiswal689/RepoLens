from pathlib import Path

from llama_index.core import Document
import pymupdf, pymupdf4llm

from app.file_handling.parsing_errors import ParsingErrorCode, DocumentParsingError

class StructuredPDFReader:

    def load_data(self, file: Path) -> list[Document]:

        try:
            with pymupdf.open(str(file)) as pdf:

                if pdf.needs_pass:
                    raise DocumentParsingError(
                        ParsingErrorCode.ENCRYPTED_DOCUMENT,
                        f"Document requires decryption: {file.name}"
                    )

                pages = pymupdf4llm.to_markdown(
                    pdf,
                    page_chunks=True
                )

        except pymupdf.FileDataError as e:
            raise DocumentParsingError(
                ParsingErrorCode.CORRUPT_DOCUMENT,
                f"Unable to parse PDF: {file.name}"
            ) from e

        return [
            Document(
                text=page["text"],
                metadata={
                    "page_number": page["metadata"]["page_number"]
                }
            )
            for page in pages
        ]


class TextReader:

    def load_data(self, file: Path) -> list[Document]:

        return [
            Document(
                text=file.read_text(encoding="utf-8")
            )
        ]


READERS = {
    ".pdf": StructuredPDFReader,
    ".txt": TextReader,
    ".md": TextReader
}