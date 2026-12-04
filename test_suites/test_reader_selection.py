from pathlib import Path
from llama_index.readers.file import PDFReader, MarkdownReader
from llama_index.core import Document

class TextReader:
    def load_data(self, file: Path) -> list[Document]:
        return [
            Document(text=file.read_text(encoding="utf-8"))
        ]

READERS = {
    ".pdf" : PDFReader,
    ".txt" : TextReader,
    ".md" : MarkdownReader
}

class DocumentLoader:
    def get_reader(self, path: Path):
        ext = path.suffix.lower()
        reader_class = READERS[ext]
        return reader_class()


loader = DocumentLoader()

files = [
    "90DayGym.pdf",
    "notes.txt",
    "README.md",
    "tutorial.PDF"
]

reader1 = loader.get_reader(Path("first.pdf"))
reader2 = loader.get_reader(Path("second.pdf"))

print(reader1 is reader2)

print(type(reader1) is type(reader2))