from pathlib import Path

from llama_index.core import Document
import pymupdf, pymupdf4llm

from app.services.file_handling.parsing_errors import ParsingErrorCode, DocumentParsingError

class StructuredPDFReader:

    def load_data(self, pdf_bytes: bytes, filename: str) -> list[Document]:

        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentParsingError(
                        ParsingErrorCode.ENCRYPTED_DOCUMENT,
                        f"Document requires decryption: {filename}"
                    )

                pages = pymupdf4llm.to_markdown(
                    pdf,
                    page_chunks=True
                )
        except pymupdf.FileDataError as e:
            raise DocumentParsingError(
                ParsingErrorCode.CORRUPT_DOCUMENT,
                f"Unable to parse PDF: {filename}"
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