from pathlib import Path
from llama_index.core import Document

from app.services.file_handling.metadata import MetadataBuilder
from app.services.file_handling.readers_registry import READERS

class DocumentLoader:
    @staticmethod
    def get_reader(path: Path):
        return READERS[path.suffix.lower()]()

    def load_documents(self, tmp_path: Path, original_filename: str) -> list[Document]:
        original_path = Path(original_filename)
        ext = original_path.suffix.lower()
        reader = self.get_reader(original_path)

        if ext == ".pdf":
            pdf_bytes = tmp_path.read_bytes()
            documents = reader.load_data(pdf_bytes=pdf_bytes, filename=original_path.name)
        else:
            # TextReader expects a Path object
            documents = reader.load_data(file=tmp_path)

        common_metadata = MetadataBuilder.build_common_metadata(path=original_path)

        for doc in documents:
            doc.metadata.update(common_metadata)

        return documents
